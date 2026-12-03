"""Self-contained, printable local analysis report."""

from base64 import b64encode
from html import escape
from .presentation import signal as number, points, signal_level


def picture(directory, name, title):
    if not name:
        return ''
    path = directory / name
    if path.parent.resolve() != directory.resolve() or not path.is_file() or path.suffix not in {'.jpg', '.gif'}:
        return ''
    mime = 'jpeg' if path.suffix == '.jpg' else 'gif'
    data = b64encode(path.read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/{mime};base64,{data}" alt="{escape(title)}"><figcaption>{escape(title)}</figcaption></figure>'


def chart(frames, clips, duration, threshold, regions):
    width, height = 760, 150
    x = lambda t: 32 + min(1, max(0, t/max(duration, .001))) * (width-44)
    y = lambda score: 10 + (1-score) * (height-33)
    parts = [f'<rect x="{x(r["start"]):.2f}" y="10" width="{x(r["end"])-x(r["start"]):.2f}" height="117" fill="#f8dcd1"/>' for r in regions]
    for tick in (0, .5, 1):
        parts.append(f'<text x="3" y="{y(tick)+4:.2f}">{tick*100:g}</text><path d="M32 {y(tick):.2f}H748" stroke="#dbe1df"/>')
    parts.append(f'<path d="M32 {y(threshold):.2f}H748" stroke="#a65043" stroke-dasharray="4 4"/>')
    for values, color in (([(f['time'], f['spatial']) for f in frames], '#387452'),
                          ([((c['start']+c['end'])/2, c['temporal']) for c in clips], '#4265a3')):
        coords = [(x(t), y(s)) for t, s in values]
        points = ' '.join(f'{a:.2f},{b:.2f}' for a, b in coords)
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
        parts.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2" fill="{color}"/>' for a, b in coords)
    parts.append(f'<text x="32" y="145">0 с</text><text x="748" y="145" text-anchor="end">{duration:.1f} с</text>')
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Оценки по времени">{"".join(parts)}</svg>'


def spectrum_chart(values):
    bars = []
    for i, value in enumerate(values):
        h = max(0., min(80., 80.+value))
        bars.append(f'<rect x="{i*31+25}" y="{88-h:.2f}" width="25" height="{h:.2f}" fill="#81639c"/>')
    return ('<svg viewBox="0 0 345 110" role="img" aria-label="Спектр кадра">'
            '<text x="1" y="12">0</text><text x="0" y="88">−80</text>' + ''.join(bars) +
            '<text x="25" y="105">Низкие частоты</text><text x="335" y="105" text-anchor="end">Высокие частоты</text></svg>')



def score_guide(kind, spectral_threshold=None, threshold=.65):
    labels = {'spatial':'Изображение', 'temporal':'Движение', 'spectral':'Спектр'}
    details = {
        'spatial': 'Сигнал выбранного кадра объединяет 50% оценки полного кадра и 50% среднего пяти участков. Среднее по видео считается по всем проверенным кадрам: это другая величина. Grad-CAM и рамка участка не являются масками подмены.',
        'temporal': 'Одна оценка относится к клипу движения длиной 2,25 секунды. Клипы перекрываются. Оптический поток показывает смещения, а изменение при обнулении зоны измеряется в пунктах шкалы, не в вероятности.',
        'spectral': 'Одна оценка относится ко всему видео и объединяет признаки трёх кадров, их частот и шума. Если лицо не найдено, используются признаки общего кадра. График энергии в дБ не является шкалой подозрения.',
    }
    threshold_text = (f'Порог этой модели: {number(spectral_threshold)}. Превышение даёт повод для дополнительной проверки, но не выделяет подозрительный интервал само по себе.'
                      if spectral_threshold is not None else 'Спектральная оценка или её порог недоступны в этом анализе.') if kind == 'spectral' else f'Сильный сигнал начинается от {number(threshold)}. Слабый — ниже 35 из 100; между ними сигнал повышенный.'
    return (f'<details class="score-guide"><summary>Как читать оценку «{labels[kind]}»</summary>'
            '<p>Это сила признаков на условной шкале 0–100. Например, 0,639 в исходных данных превращается в 63,9 из 100. Это не 63,9% вероятности фейка.</p>'
            f'<p>{details[kind]}</p><p>{threshold_text}</p>'
            '<p>Доля модели — её вес в сводном индексе, а не точность. Итог зависит также от повторяемости и совпадения сигналов изображения и движения по времени. Один высокий индекс не доказывает вмешательство, а низкий не подтверждает подлинность.</p>'
            '<p>Числа округлены для чтения. Пороги проверяются по исходным значениям; в JSON и CSV сохранена шкала 0–1.</p></details>')


def render_report(job, directory):
    summary, meta = job['summary'], job['metadata']
    spectral = job.get('spectral') or {}
    frames, clips = job.get('frames', []), job.get('clips', [])
    regions = summary.get('segments', [])
    reviews = summary.get('review_segments', [])
    verdicts = {'suspected': 'Возможное вмешательство', 'uncertain': 'Нужна дополнительная проверка',
                'no_signals': 'Сильных признаков не найдено'}
    reasons = {'cross_branch_intervals': 'Кадр и движение дали высокий сигнал в одном участке.',
               'single_branch_persistence': 'Повторяется сигнал одной модели.',
               'isolated_high_scores': 'Отдельные высокие отсчёты без подтверждения.',
               'elevated_mean_score': 'Повышенный средний сигнал.', 'branch_disagreement': 'Оценки веток расходятся.',
               'motion_not_complete': 'Движение оценено не полностью.', 'spectral_review': 'Спектр дал повод для проверки.',
               'low_scores_with_complete_motion': 'Нет оснований для тревоги в проверенных отсчётах.'}
    reason = ' '.join(reasons.get(key, '') for key in summary.get('reasons', []))
    weights = summary.get('weights', {})
    labels = {'spatial': 'Изображение', 'temporal': 'Движение', 'spectral': 'Спектр'}
    rows = []
    for key, label in labels.items():
        value = summary.get(key)
        boundary = spectral.get('threshold') if key == 'spectral' else summary['threshold']
        level = signal_level(value, boundary) if isinstance(boundary, (int, float)) else 'Порог недоступен'
        if value is None:
            level = 'Модель не участвовала'
        weight = weights.get(key)
        share = ('Не участвовала' if weight == 0 else f'{weight:.0%}') if isinstance(weight, (int, float)) else 'Доля не указана'
        rows.append(f'<tr><th>{label}</th><td>{number(value)}<small class="signal-category">{level}</small></td><td>{share}</td></tr>')
    rows = ''.join(rows)
    versions = ''.join(f'<li>{escape(labels[key])}: {escape(str(model.get("recipe", "—")))} '
                       f'<code>{escape(str(model.get("sha256", "—")))}</code></li>'
                       for key, model in job.get('models', {}).items() if key in labels)
    listing = ''.join(f'<li>{r["start"]:.2f}–{r["end"]:.2f} с · {label}</li>' for spans, label in
                      ((regions, 'совпадение двух веток'), (reviews, 'ручная проверка')) for r in spans)
    supported = [f for f in frames if f.get('heatmap') or f.get('patch_image')]
    chosen = sorted(supported, key=lambda f: (any(s['start'] <= f['time'] < s['end'] for s in regions+reviews),
                                               f['spatial']), reverse=True)[:3]
    images = ''.join(picture(directory, f['image'], f"Кадр {f['time']:.2f} с · сигнал {number(f['spatial'])}") +
                     picture(directory, f.get('heatmap') if f.get('heat_valid') else None,
                             f"Grad-CAM · {f['time']:.2f} с") + picture(directory, f.get('patch_image'),
                             f"Наибольшая оценка участка · {number(max(f.get('patch_scores') or [None]))}") for f in chosen)
    top_clip = max(clips, key=lambda c: (bool(c.get('influence_image')), c['temporal']), default=None)
    motion = picture(directory, top_clip.get('flow'), f"{top_clip['start']:.2f}–{top_clip['end']:.2f} с · {number(top_clip['temporal'])}") if top_clip else ''
    if top_clip:
        motion += picture(directory, top_clip.get('influence_image'),
                          f"Влияние потока · максимальное снижение сигнала {points(top_clip.get('influence_peak_drop'))}")
    spectra = ''.join('<div>' + picture(directory, s['image'], f"Яркость · {s['time']:.2f} с") +
                      spectrum_chart(s['bands_db']) + '</div>' for s in spectral.get('samples', []))
    variants = spectral.get('variants', {})
    variants_table = ''.join(f'<tr><th>{label}</th><td>{number(variants[key]["score"])}</td><td>{number(variants[key]["threshold"])}</td></tr>'
                             for key, label in (('spectrum', 'Только спектр'), ('noise', 'Шумовой остаток'),
                                 ('combined', 'Полный кадр'), ('face', 'Только лицо'), ('full_face', 'Кадр + лицо'))
                             if key in variants)
    variants_table = '<table><tr><th>Вариант</th><th>Сила сигнала</th><th>Порог</th></tr>'+variants_table+'</table>' if variants_table else ''
    warnings = ''.join(f'<li>{escape(warning)}</li>' for warning in job.get('warnings', []))
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Цифровой след · Отчёт анализа</title><style>
*{{box-sizing:border-box}}body{{font:16px/1.55 system-ui,sans-serif;color:#202925;margin:0;background:#f3f5f3}}main{{max-width:940px;margin:auto;background:white;padding:clamp(18px,5%,48px)}}header{{border-top:4px solid #427355;padding-top:18px}}h1,h2{{line-height:1.2}}h2{{border-top:1px solid #dde3df;padding-top:16px;margin-top:30px}}p,td{{overflow-wrap:anywhere}}small,figcaption{{color:#53625a}}table{{border-collapse:collapse;width:100%;text-align:left}}th,td{{border-bottom:1px solid #dde3df;padding:7px}}svg{{width:100%;height:auto;font-size:11px}}.images{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:14px}}figure{{margin:0;break-inside:avoid}}img{{width:100%;max-height:340px;object-fit:contain;background:#18221d;border-radius:5px}}.signal-category{{display:block;margin-top:3px;font-size:12px}}.score-guide{{padding:12px 0;border-bottom:1px solid #dde3df;margin-bottom:14px}}.score-guide summary{{cursor:pointer;color:#315b3e;font-weight:600;padding:6px 0}}.score-guide p{{font-size:14px;line-height:1.8}}@media print{{body{{background:white}}main{{padding:0}}h2{{break-after:avoid}}}}
</style><main><header><small>ЦИФРОВОЙ СЛЕД / ЛОКАЛЬНЫЙ АНАЛИЗ</small><h1>{verdicts.get(summary['verdict'], 'Результат проверки')}</h1>
<p><strong>{escape(job['filename'])}</strong> · {meta['width']} × {meta['height']} · {meta['duration']:.2f} с</p><p>{reason}</p>
<p>Сводный индекс: <strong>{number(summary['combined'])}</strong> · правило {escape(summary.get('policy', 'Цифровой след'))}</p></header>
<h2>Сигналы моделей</h2><p>Шкала 0–100 показывает силу замеченных признаков, а не вероятность фейка. Сводный индекс объединяет средние сигналы; итоговое решение также учитывает совпадение по времени. Отсутствующая оценка не равна нулю.</p><table><tr><th>Модель</th><th>Сигнал по видео</th><th>Доля в индексе</th></tr>{rows}</table>
<ul style="overflow-wrap:anywhere">{versions}</ul>
<p>Кадры: {len(frames)} · клипы: {len(clips)}/{summary.get('coverage', {}).get('expected_clips', len(clips))} · лицо в {spectral.get('face_frames', 0)} спектральных кадрах.</p>
<h2>График по времени</h2><p><small>Зелёный — изображение; синий — движение; пунктир — фиксированный порог {number(summary['threshold'])}. У спектра один сигнал на всё видео, не линия во времени.</small></p>
{chart(frames, clips, meta['duration'], summary['threshold'], regions)}<ul>{listing or '<li>Выделенных интервалов нет.</li>'}</ul>
<h2>Изображение и карты влияния</h2>{score_guide('spatial', threshold=summary['threshold'])}<p>Grad-CAM показывает области, поддержавшие оценку полного кадра. Рамка показывает один из пяти участков с максимальной оценкой. Это не маска подмены.</p><div class="images">{images}</div>
<h2>Движение</h2>{score_guide('temporal', threshold=summary['threshold'])}<p>Оптический поток: цвет показывает направление, яркость — величину смещения. На второй карте выделены области, обнуление потока которых уменьшило оценку клипа. Карта не устанавливает причину смещения.</p><div class="images">{motion or 'Клипы движения недоступны.'}</div>
<h2>Спектр</h2>{score_guide('spectral', spectral.get('threshold'))}<p>Кадры яркости, энергия частотных полос (дБ) и область лица, если она найдена. Рамка не обозначает подмену.</p><div class="images">{spectra or 'Спектральный анализ недоступен.'}</div>{variants_table}
{f'<h2>Ограничения этой проверки</h2><ul>{warnings}</ul>' if warnings else ''}
<p><small>Оценки не являются вероятностями. Результат не доказывает ни вмешательство, ни подлинность видео.</small></p></main></html>'''
