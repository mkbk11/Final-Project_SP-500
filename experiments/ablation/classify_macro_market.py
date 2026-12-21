"""Compare four point-in-time feature groups on the same forward test dates."""

from collections import defaultdict
import json
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import exchange_calendars as xcals
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve

from check_stability import bootstrap_auc, forward_windows, interval, sample_blocks
from run_ablation import DATA_ROOT, HERE, ORIGINAL, build_features, fit_model, format_table, label_samples, load_daily


DATA = HERE / '分类跨市场宏观'
MARKET_DIR = DATA_ROOT / 'market'
FIRST_INPUT = pd.Timestamp('2009-01-01')
LAST_INPUT = pd.Timestamp('2026-11-12')
FIRST_TEST_YEAR = 2015
EASTERN = 'America/New_York'
MARKET = ['vix_close', 'vix_change', 'treasury_2y_change_bp', 'dxy_change_pct', 'wti_change_usd']
MACRO = ['cpi_release', 'cpi_mom_pct', 'payroll_release', 'payroll_change_k', 'fomc_statement', 'fomc_change_bp']
GROUPS = {'A 原特征': ORIGINAL, 'B 跨市场': [*ORIGINAL, *MARKET],
          'C 宏观公告': [*ORIGINAL, *MACRO], 'D 跨市场 + 宏观': [*ORIGINAL, *MARKET, *MACRO]}


def read_market_close(filename, symbol):
    chart = json.loads((MARKET_DIR / filename).read_text(encoding='utf-8'))['chart']['result'][0]
    if chart['meta']['symbol'] != symbol:
        raise ValueError(f'Unexpected symbol in {filename}.')
    dates = pd.to_datetime(chart['timestamp'], unit='s', utc=True).tz_convert(EASTERN)
    dates = dates.tz_localize(None).normalize()
    values = chart['indicators']['quote'][0]['close']
    close = pd.Series(values, index=dates, dtype=float).dropna().sort_index()
    if not close.index.is_unique:
        raise ValueError(f'Duplicate nonmissing observations in {filename}.')
    return close


def market_features(dates):
    raw_vix = pd.read_csv(MARKET_DIR / 'vix_history.csv', usecols=['DATE', 'CLOSE'])
    vix = raw_vix.set_index(pd.to_datetime(raw_vix['DATE'], format='%m/%d/%Y'))['CLOSE'].sort_index()
    yields = []
    for file, date_format in (('treasury_archive.csv', '%m/%d/%y'), ('treasury_2025.csv', '%m/%d/%Y'),
                              ('treasury_example.csv', '%m/%d/%Y')):
        raw = pd.read_csv(MARKET_DIR / file, usecols=['Date', '2 Yr'])
        yields.append(raw.set_index(pd.to_datetime(raw['Date'], format=date_format))['2 Yr'])
    treasury = pd.concat(yields, verify_integrity=True).dropna().sort_index()
    dxy = read_market_close('dxy.json', 'DX-Y.NYB')
    wti = read_market_close('wti.json', 'CL=F')
    series = (vix, vix.diff(), treasury.diff() * 100,
              dxy.pct_change(fill_method=None) * 100, wti.diff())
    features = pd.DataFrame(index=dates)
    for name, values in zip(MARKET, series, strict=True):
        observed = values.index
        lag_days = np.ones(len(observed), dtype=int)
        if name == 'treasury_2y_change_bp':
            # H.15 moved from weekly releases with interim updates to daily publication in October 2016.
            lag_days[observed < '2016-10-11'] = 7
        available = pd.Series(values.to_numpy(), index=observed + pd.to_timedelta(lag_days, unit='D'))
        # During the publication transition a later observation can supersede a delayed older one.
        available = available.loc[~available.index.duplicated(keep='last')].sort_index().dropna()
        features[name] = available.reindex(dates, method='ffill', tolerance=pd.Timedelta(days=7))
    return features


def first_release_values(filename):
    """Read Date and First from the Philadelphia Fed's fixed DATA worksheet."""
    with ZipFile(DATA / filename) as book:
        strings = [''.join(element.itertext()) for element in
                   ElementTree.fromstring(book.read('xl/sharedStrings.xml'))]
        sheet = ElementTree.fromstring(book.read('xl/worksheets/sheet2.xml'))
    values = {}
    for row in sheet.findall('.//{*}row'):
        cells = {re.sub(r'\d+$', '', cell.attrib['r']): cell for cell in row.findall('{*}c')}
        first = cells.get('A')
        if first is None or first.get('t') != 's':
            continue
        month = strings[int(first.findtext('{*}v'))]
        if not re.fullmatch(r'\d{4}:\d{2}', month):
            continue
        value = cells.get('B')
        if value is not None and value.findtext('{*}v') is not None and value.get('t') != 's':
            values[month.replace(':', '-')] = float(value.findtext('{*}v'))
    return values


def bls_events(kind, source):
    files = {'cpi': ('bls_cpi_mirror.html', 'pcpi_probe.xlsx', 'Consumer Price Index'),
             'empsit': ('bls_jobs_mirror.html', 'payroll_first.xlsx', 'Employment Situation')}
    archive, workbook, series_name = files[kind]
    old = BeautifulSoup((DATA / archive).read_bytes(), 'html.parser')
    release_dates = {}
    for link in old.select('a[href*="/archives/"]'):
        match = re.search(rf'/{kind}_(\d{{8}})\.(?:htm|txt)$', link['href'], re.I)
        title = link.get_text(' ', strip=True)
        if match and title.endswith(series_name):
            month = pd.to_datetime(title.removesuffix(series_name).strip(), format='%B %Y')
            release_dates[f'{month:%Y-%m}'] = pd.to_datetime(match.group(1), format='%m%d%Y')
    release_dates.update({month: pd.Timestamp(date) for month, date in source[kind].items()})

    first = first_release_values(workbook)
    if kind == 'cpi':
        first = {month: round(100 * np.expm1(np.log1p(value / 100) / 12), 1) for month, value in first.items()}
        first['2026-10'] = 0.4  # BLS bulletin on 2026-11-10, published after the workbook snapshot.
        first.pop('2025-11', None)  # The bulletin gives a two-month change after the October shutdown gap.
    else:
        first['2025-09'] = 119.0  # BLS bulletin delayed to 2025-11-20.
        first['2026-10'] = 165.0  # BLS bulletin on 2026-11-06.
    rows = [(month, date, first.get(month, np.nan)) for month, date in release_dates.items()
            if FIRST_INPUT <= date <= LAST_INPUT]
    frame = pd.DataFrame(rows, columns=['reference_month', 'date', 'value']).sort_values('date')
    expected = set(pd.period_range('2008-12', '2026-10', freq='M').astype(str)) - {'2025-10'}
    if set(frame['reference_month']) != expected or frame['date'].duplicated().any():
        raise ValueError(f'Unexpected missing or duplicate archive release: {kind}.')
    missing = set(frame.loc[frame['value'].isna(), 'reference_month'])
    if missing != ({'2025-11'} if kind == 'cpi' else set()):
        raise ValueError(f'Unexpected unavailable first release values in {kind}: {sorted(missing)}.')
    return frame.assign(time='08:30')


def fomc_events():
    dates = set()
    pages = sorted(DATA.glob('fed_history_*.html')) + [DATA / 'fed_calendar.html']
    for page in pages:
        document = BeautifulSoup(page.read_bytes(), 'html.parser')
        for link in document.select('a[href]'):
            match = re.search(r'/newsevents/press(?:releases/monetary|/monetary/)(\d{8})a\.htm$', link['href'], re.I)
            if match and link.get_text(' ', strip=True) in ('Statement', 'HTML'):
                date = pd.to_datetime(match.group(1), format='%Y%m%d')
                if FIRST_INPUT <= date <= LAST_INPUT:
                    dates.add(date)
    if {date.year for date in dates} != set(range(2009, 2027)):
        raise ValueError('Incomplete FOMC statement calendar.')
    changes = dict.fromkeys(dates, 0)
    document = BeautifulSoup((DATA / 'fed_rate.html').read_bytes(), 'html.parser')
    for table in document.find_all('table'):
        year = table.find_previous(['h2', 'h3', 'h4', 'h5']).get_text(' ', strip=True)
        if not year.isdigit() or not 2009 <= int(year) <= 2026:
            continue
        for row in table.find_all('tr'):
            cells = [cell.get_text(' ', strip=True) for cell in row.find_all('td')]
            if len(cells) != 4:
                continue
            effective = pd.to_datetime(f'{cells[0].replace("*", "").strip()} {year}', format='%B %d %Y')
            if effective > LAST_INPUT:
                continue
            candidates = {effective, effective - pd.Timedelta(days=1)} & dates
            if len(candidates) != 1:
                raise ValueError(f'Cannot match effective rate change to a statement: {effective:%Y-%m-%d}')
            changes[candidates.pop()] = int(cells[1]) - int(cells[2])
    frame = pd.DataFrame({'date': sorted(dates)})
    frame['value'] = frame['date'].map(changes)
    # Regular statements inside the normal session map to the same close. Explicit exceptions matter only
    # on early closes, weekends, or after normal hours. The two Sunday statements map to the next close.
    known = {'2020-03-03': '10:00', '2020-03-15': '17:00', '2020-03-23': '08:00',
             '2019-10-11': '11:00', '2010-05-09': '21:00'}
    regular = pd.Series(np.where(frame['date'] >= '2013-03-20', '14:00', '14:15'), index=frame.index)
    frame['time'] = frame['date'].dt.strftime('%Y-%m-%d').map(known).fillna(regular)
    return frame


def macro_features(dates):
    calendar = xcals.get_calendar('XNYS', start=FIRST_INPUT, end=LAST_INPUT)
    closes = calendar.schedule['close'].reindex(dates)
    if closes.isna().any():
        raise ValueError('A signal date is missing its NYSE close time.')
    # Replay the recorded release values and timestamps without HTML mirrors.
    # The original extraction path remains available with the full local archive.
    archive = DATA / 'bls_archive_dates_2020_2026.json'
    if archive.exists():
        source = json.loads(archive.read_text(encoding='utf-8'))
        events = (bls_events('cpi', source), bls_events('empsit', source), fomc_events())
    else:
        recorded = pd.read_csv(DATA / '公告对齐记录.csv', parse_dates=['date', 'signal_date'])
        recorded = recorded.rename(columns={'alignment_time_et': 'time'})
        if set(recorded.kind) != set(MACRO[::2]):
            raise ValueError('Invalid macro release groups.')
        events = [recorded.loc[recorded.kind == kind].copy() for kind in MACRO[::2]]
    flags = np.zeros((len(dates), len(MACRO)))
    audit = []
    for table, (flag_name, value_name) in zip(events, zip(MACRO[::2], MACRO[1::2]), strict=True):
        times = pd.to_datetime(table['date'].dt.strftime('%Y-%m-%d') + ' ' + table['time'])
        times = times.dt.tz_localize(EASTERN).dt.tz_convert('UTC')
        positions = closes.searchsorted(times, side='left')
        valid = positions < len(closes)
        if len(set(positions[valid])) != valid.sum():
            raise ValueError(f'Multiple {flag_name} events map to the same close.')
        if 'signal_date' in table and not dates[positions[valid]].equals(pd.DatetimeIndex(table.loc[valid, 'signal_date'])):
            raise ValueError('Release alignment differs from the saved experiment.')
        column = MACRO.index(flag_name)
        flags[positions[valid], column] = 1
        flags[positions[valid], column + 1] = table.loc[valid, 'value']
        audit.append(table.loc[valid].assign(kind=flag_name, signal_date=dates[positions[valid]], value_name=value_name))
    return pd.DataFrame(flags, columns=MACRO, index=dates), pd.concat(audit, ignore_index=True)


def evaluate():
    bars = load_daily().loc[:LAST_INPUT]
    features = build_features(bars).loc[FIRST_INPUT:, ORIGINAL]
    market = market_features(features.index)
    macro, events = macro_features(features.index)
    joined = features.join([market, macro])
    samples = label_samples(bars, joined).loc[FIRST_INPUT:].dropna(subset=[*ORIGINAL, *MARKET])
    totals = defaultdict(list)
    periods = []
    rng = np.random.default_rng(42)
    for name, splits in forward_windows(samples):
        if int(name[:4]) < FIRST_TEST_YEAR:
            continue
        test = splits['test']
        y_test = test['target_class'].to_numpy(dtype=int)
        y_val = splits['val']['target_class'].to_numpy(dtype=int)
        blocks = sample_blocks(len(test), rng)
        periods.append((name, len(test), int(y_test.sum()), *[int(test[flag].sum()) for flag in MACRO[::2]]))
        for group, columns in GROUPS.items():
            model, matrices = fit_model(splits, columns, 'binary:logistic', 'auc', 'target_class')
            val = model.predict(matrices['val'])
            fpr, tpr, thresholds = roc_curve(y_val, val)
            cutoff = thresholds[1:][np.argmax((tpr - fpr)[1:])]
            scores = model.predict(matrices['test'])
            decision = scores >= cutoff
            values = (roc_auc_score(y_test, scores), average_precision_score(y_test, scores),
                      balanced_accuracy_score(y_test, decision), f1_score(y_test, decision, zero_division=0))
            totals[group].append((values, bootstrap_auc(y_test, scores, blocks)))
        print(f'已完成 {name}', flush=True)
    return totals, periods, events


def auc_delta(test, reference):
    scores, draws = zip(*test, strict=True)
    base, base_draws = zip(*reference, strict=True)
    deltas = np.asarray(scores)[:, 0] - np.asarray(base)[:, 0]
    change = np.nanmean(np.asarray(draws) - np.asarray(base_draws), axis=0)
    return f'{deltas.mean():+.4f} {interval(change, 4)}', f'{sum(deltas > 1e-12)}/{len(deltas)}'


def main():
    totals, periods, events = evaluate()
    base = totals[next(iter(GROUPS))]
    rows = []
    for name, columns in GROUPS.items():
        values = np.mean([row for row, _ in totals[name]], axis=0)
        delta, wins = ('—', '—') if totals[name] is base else auc_delta(totals[name], base)
        auc, ap, balanced, f1 = values
        rows.append((name, len(columns), f'{auc:.4f}', f'{ap:.4f}', f'{balanced:.2%}', f'{f1:.4f}', delta, wins))
    pairwise = [(label, *auc_delta(totals[full], totals[without])) for label, full, without in (
        ('D − B（加入宏观）', 'D 跨市场 + 宏观', 'B 跨市场'),
        ('D − C（加入跨市场）', 'D 跨市场 + 宏观', 'C 宏观公告'),
    )]
    n = sum(row[1] for row in periods)
    pos = sum(row[2] for row in periods)
    coverage = f'{len(periods)} 个前推测试期，{n:,} 条测试样本，正类 {pos:,} 条（{pos/n:.2%}）。'
    sources = (
        '[Cboe VIX](https://www.cboe.com/tradable_products/vix/vix_historical_data) · '
        '[美国财政部收益率档案](https://home.treasury.gov/interest-rates-data-csv-archive/) · '
        '[H.15 发布时刻](https://www.federalreserve.gov/feeds/H15.html) · '
        '[美元指数日线](https://finance.yahoo.com/quote/DX-Y.NYB/history/) · '
        '[WTI 期货日线](https://finance.yahoo.com/quote/CL%3DF/history/) · '
        '[BLS CPI 公告](https://www.bls.gov/bls/news-release/cpi.htm) · '
        '[BLS 非农公告](https://www.bls.gov/bls/news-release/empsit.htm) · '
        '[费城联储 CPI 首发值](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/pcpi) · '
        '[费城联储非农首发值](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/employ) · '
        '[FOMC 声明日历](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · '
        '[利率调整](https://www.federalreserve.gov/monetarypolicy/openmarket.htm)'
    )
    report = '\n\n'.join((
        '在 t 日收盘预测 t+1 开盘至 t+2 开盘收益是否严格超过 +0.20%。' + coverage +
        '各组使用同一 XGBoost 配置和相同样本。训练从 2009 年起扩展，紧接测试前的两个日历年用于验证，'
        '测试约两年。验证集按 ROC-AUC 选轮次、按平衡准确率选阈值。所有指标按测试期等权平均。',
        format_table('四组分类对照', ('ROC-AUC', 'AP', '平衡准确率', 'F1', 'ΔAUC 对 A [95% 区间]', '优于 A 期数'),
                     rows, ('组别', '特征数')),
        format_table('新增特征的直接对照', ('ΔAUC [95% 区间]', '改善期数'), pairwise, ('比较',)),
        format_table('测试期样本与公告数', ('正类', 'CPI 公告', '非农公告', 'FOMC 声明'),
                     periods, ('测试期', '样本数')),
        'A 沿用项目原 6 项 OHLC 衍生特征。B 使用 VIX 水平和点数变化、2 年期美债收益率基点变化、'
        '美元指数百分比变化和 WTI 期货美元价差。日线取信号日前最新可用值，2016-10-11 以前的收益率另采用 7 日滞后。'
        'C 的数值分别是首次公开的 CPI 季调月率、非农新增人数（千人）和 FOMC 利率变动（基点），'
        '各配一个发布标记。2025 年 11 月 CPI 公告给出跨两个月的季调变动，保留发布标记，单月数值留空。'
        '非交易日或收盘后发生的公告计入下一次交易收盘。FOMC 按官方声明日期和适用的常规发布时刻归属，'
        '并单独处理非交易日和非例行时刻的声明。ΔAUC 区间来自 2,000 次配对分块重采样，每块 20 个交易样本。',
        sources,
    )) + '\n'
    (DATA / '分类对照结果.md').write_text(report, encoding='utf-8')
    if (DATA / 'bls_archive_dates_2020_2026.json').exists():
        events.rename(columns={'time': 'alignment_time_et'}).to_csv(DATA / '公告对齐记录.csv', index=False, encoding='utf-8-sig')
    print(report, flush=True)


if __name__ == '__main__':
    main()
