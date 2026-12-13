
"""Build a compact report from a Noise Lab dataset sweep."""
import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from html import escape
from itertools import chain
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FLAGS = ("Δ", "Δ²", "F0", "Тихие кадры", "ZCR", "Центр", "Граница 85%", "Плоскостность", "ВЧ", "Поток")
MASKS = 1 << len(FLAGS)
TOTAL = 30 * 31 // 2 * MASKS
BASE_COLUMNS = ("index", "mel", "mfcc", "mask", "correct", "tested",
                "macro_accuracy", "mean_margin", "min_margin")
DATASET_VERSIONS = {"# NoiseLab dataset v1": 2, "# NoiseLab dataset v2": 3, "# NoiseLab dataset v3": 4}
WEIGHTING = {"coordinate": "равный масштаб координат", "group": "баланс групп признаков"}
METRICS = ("Макроточность", "Микроточность", "Средний отрыв", "Мин. отрыв")
CORR_LABELS = ("Mel", "MFCC", *FLAGS, *METRICS)
BITS = ((np.arange(MASKS)[:, None] >> np.arange(len(FLAGS))) & 1).astype(float)


@dataclass
class Manifest:
    signature: str
    catalog_count: int
    speakers: dict
    files: list
    singletons: list
    version: int
    weighting: str


@dataclass
class Result:
    mel: int
    mfcc: int
    mask: int
    correct: int
    macro: float
    margin: float
    minimum: float
    details: str

    def rank(self):
        return self.macro, self.correct, self.margin, self.minimum, -self.mel, -self.mfcc, -self.mask


def get_manifest(source):
    meta = source.readline().rstrip("\r\n").split("\t")
    if len(meta) != 4 or meta[0] not in DATASET_VERSIONS or int(meta[2]) != TOTAL:
        raise ValueError("Выберите TSV, сохранённый кнопкой «Перебор базы…».")
    version = DATASET_VERSIONS[meta[0]]
    manifest = Manifest(meta[1], int(meta[3]), {}, [], [], version, "coordinate" if version == 2 else "")
    line = source.readline()
    while line.startswith("#"):
        tag, *values = line.rstrip("\r\n").split("\t")
        if tag == "# weighting" and len(values) == 1 and not manifest.weighting and values[0] in WEIGHTING:
            manifest.weighting = values[0]
        elif tag == "# speaker" and len(values) == 2:
            index, name = values
            if int(index) != len(manifest.speakers) + 1:
                raise ValueError("Нарушена нумерация говорящих.")
            manifest.speakers[int(index)] = name
        elif tag == "# file" and len(values) == 3:
            index, speaker, filename = values
            if int(index) != len(manifest.files) + 1:
                raise ValueError("Нарушена нумерация WAV.")
            manifest.files.append((int(speaker), filename))
        elif tag == "# singleton" and len(values) == 2:
            manifest.singletons.append(tuple(values))
        else:
            raise ValueError("Неизвестная строка метаданных.")
        line = source.readline()

    if not manifest.weighting:
        raise ValueError("В отчёте отсутствует режим весов.")
    if not manifest.files or len(manifest.speakers) < 2:
        raise ValueError("В отчёте нет проверяемых WAV или меньше двух говорящих.")
    if any(speaker not in manifest.speakers for speaker, _ in manifest.files):
        raise ValueError("В каталоге отсутствует метка проверяемого говорящего.")
    if len(manifest.files) + len(manifest.singletons) != manifest.catalog_count:
        raise ValueError("Число WAV в метаданных не совпадает с заявленным.")
    details = chain.from_iterable((f"winner_{i}", f"margin_{i}")
                                 for i in range(1, len(manifest.files) + 1))
    if line.rstrip("\r\n").split("\t") != [*BASE_COLUMNS, *details]:
        raise ValueError("Столбцы TSV не совпадают с форматом Noise Lab.")
    return manifest


def feature_names(mask):
    return ", ".join(label for i, label in enumerate(FLAGS) if mask & (1 << i)) or "только MFCC"


class Study:
    def __init__(self, manifest):
        self.manifest = manifest
        self.n = 0
        self.hist = np.zeros(len(manifest.files) + 1, dtype=np.int64)
        self.mask_count = np.zeros(MASKS, dtype=np.int64)
        self.mask_sum = np.zeros((MASKS, 4))
        self.heat = np.full((30, 30), np.nan)
        self.best_mask = [None] * MASKS
        self.top = []
        self.baseline = None
        self.mfcc_only = None
        self.sums = np.zeros(len(CORR_LABELS))
        self.products = np.zeros((len(CORR_LABELS), len(CORR_LABELS)))
        self.effect_count = np.zeros(len(FLAGS), dtype=np.int64)
        self.effect_sum = np.zeros((len(FLAGS), 4))
        self.max_macro = -1.0

    def read(self, source):
        columns = len(BASE_COLUMNS) + 2 * len(self.manifest.files)
        chunks = (
            (mel, mfcc)
            for mel in range(1, 31)
            for mfcc in range(1, mel + 1)
        )
        expected_count = len(self.manifest.files)
        for mel, mfcc in chunks:
            block = []
            for mask in range(MASKS):
                line = source.readline()
                if not line.endswith("\n"):
                    break
                self.n += 1
                values = line.rstrip("\r\n").split("\t", 9)
                if len(values) != 10 or line.count("\t") != columns - 1:
                    raise ValueError(f"В строке варианта {self.n} неверное число столбцов.")
                index, reported_mel, reported_mfcc, reported_mask, correct, tested = map(int, values[:6])
                if (index, reported_mel, reported_mfcc, reported_mask, tested) != (
                        self.n, mel, mfcc, mask, expected_count) or not 0 <= correct <= tested:
                    raise ValueError(f"Нарушен порядок или счётчик WAV в варианте {self.n}.")
                macro, margin, minimum = map(float, values[6:9])
                if not 0 <= macro <= 1 or not -2 <= minimum <= margin <= 2:
                    raise ValueError(f"Некорректная метрика в варианте {self.n}.")
                block.append(Result(mel, mfcc, mask, correct, macro, margin, minimum, values[9]))
            if block:
                self.collect(block)
            if len(block) < MASKS:
                break
        if not self.n:
            raise ValueError("В TSV ещё нет завершённых вариантов.")
        if self.n == TOTAL and source.readline():
            raise ValueError("В TSV есть строки после последнего допустимого варианта.")

    def collect(self, block):
        size = len(block)
        mel, mfcc = block[0].mel, block[0].mfcc
        count = len(self.manifest.files)
        values = np.asarray([(r.macro, r.correct / count, r.margin, r.minimum) for r in block])
        tests = np.asarray([r.correct for r in block], dtype=int)
        self.hist += np.bincount(tests, minlength=count + 1)
        self.mask_count[:size] += 1
        self.mask_sum[:size] += values
        self.heat[mel - 1, mfcc - 1] = values[:, 0].max()
        self.max_macro = max(self.max_macro, self.heat[mel - 1, mfcc - 1])
        features = np.column_stack((np.full(size, mel), np.full(size, mfcc), BITS[:size], values))
        self.sums += features.sum(axis=0)
        self.products += features.T @ features
        for bit in range(len(FLAGS)):
            on = np.nonzero(BITS[:size, bit])[0]
            self.effect_sum[bit] += (values[on] - values[on ^ (1 << bit)]).sum(axis=0)
            self.effect_count[bit] += len(on)
        for row in block:
            masked = self.best_mask[row.mask]
            if masked is None or row.rank() > masked.rank():
                self.best_mask[row.mask] = row
            if mel == 30 and mfcc == 13:
                if row.mask == MASKS - 1:
                    self.baseline = row
                elif row.mask == 0:
                    self.mfcc_only = row
        candidates = sorted(block, key=Result.rank, reverse=True)[:30]
        self.top = sorted(self.top + candidates, key=Result.rank, reverse=True)[:30]

    def correlations(self):
        covariance = self.products - np.outer(self.sums, self.sums) / self.n
        scale = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        denominator = np.outer(scale, scale)
        correlation = np.full_like(covariance, np.nan)
        np.divide(covariance, denominator, where=denominator > 1e-10, out=correlation)
        return correlation.clip(-1, 1)

    def paired_effects(self):
        effects = np.full_like(self.effect_sum, np.nan)
        np.divide(self.effect_sum, self.effect_count[:, None],
                  where=self.effect_count[:, None] != 0, out=effects)
        return effects

    def per_file(self, result):
        cells = result.details.split("\t")
        tested = len(self.manifest.files)
        if len(cells) != 2 * tested:
            raise ValueError("Повреждён список предсказаний по WAV.")
        expected = [file[0] for file in self.manifest.files]
        winners = list(map(int, cells[::2]))
        margins = list(map(float, cells[1::2]))
        if any(winner not in self.manifest.speakers for winner in winners):
            raise ValueError("Неизвестный код победителя в проверяемой строке.")
        if any(not -2 <= margin <= 2 for margin in margins):
            raise ValueError("Некорректный отрыв отдельного WAV.")
        hits = Counter(want for want, winner in zip(expected, winners) if want == winner)
        counts = Counter(expected)
        macro = sum(hits[person] / total for person, total in counts.items()) / len(counts)
        if (sum(hits.values()) != result.correct or abs(macro - result.macro) > 1e-8 or
                abs(sum(margins) / tested - result.margin) > 1e-8 or abs(min(margins) - result.minimum) > 1e-8):
            raise ValueError("Метрики строки не совпадают с предсказаниями по WAV.")
        return [(name, self.manifest.speakers[want], self.manifest.speakers[winner],
                 int(want == winner), margin)
                for (_, name), want, winner, margin in zip(self.manifest.files, expected, winners, margins)]


def write_tsv(path, headers, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output, delimiter="\t")
        writer.writerow(headers)
        writer.writerows(rows)


def config_cells(row):
    return (row.mel, row.mfcc, row.mask, feature_names(row.mask),
            row.correct, row.macro, row.margin, row.minimum)


def save_charts(study, destination):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold"
    })

    def finish(fig, filename):
        fig.savefig(destination / filename, dpi=145, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.1, 5.2), layout="constrained")
    accuracy = study.heat * 100
    lower = min(95, 5 * np.floor(np.nanmin(accuracy) / 5))
    heat = axis.imshow(accuracy, origin="lower", extent=(0.5, 30.5, 0.5, 30.5),
                       cmap="viridis", vmin=lower, vmax=100, interpolation="none")
    best = study.top[0]
    axis.scatter(best.mfcc, best.mel, s=90, facecolors="none", edgecolors="#ff7040", linewidths=1.8)
    axis.set(title="Лучшая макроточность для каждой пары", xlabel="Коэффициенты MFCC", ylabel="Фильтры Mel",
             xticks=[1, 5, 10, 15, 20, 25, 30], yticks=[1, 5, 10, 15, 20, 25, 30])
    fig.colorbar(heat, ax=axis, label="Макроточность, %")
    finish(fig, "01-mel-mfcc.png")

    effects = study.paired_effects()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.4, 4.7), layout="constrained")
    for axis, vector, title in zip(axes, (100 * effects[:, 0], effects[:, 2]),
                                   ("Макроточность, п.п.", "Средний отрыв")):
        axis.barh(FLAGS, vector, color=np.where(vector >= 0, "#167e80", "#c95749"))
        axis.axvline(0, color="#263644", linewidth=0.8)
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.set_xlabel(title)
    axes[0].invert_yaxis()
    fig.suptitle("Влияние признаков при одинаковых остальных настройках", fontweight="bold")
    finish(fig, "02-feature-effects.png")

    fig, axis = plt.subplots(figsize=(10.5, 8.3), layout="constrained")
    corr = axis.imshow(study.correlations(), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axis.set_xticks(range(len(CORR_LABELS)), CORR_LABELS, rotation=42, ha="right")
    axis.set_yticks(range(len(CORR_LABELS)), CORR_LABELS)
    axis.set_title("Корреляции Пирсона между настройками и метриками")
    fig.colorbar(corr, ax=axis, fraction=0.04, label="Коэффициент корреляции r")
    finish(fig, "03-correlations.png")

    fig, axis = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    scores = np.arange(len(study.hist))
    active = study.hist > 0
    axis.bar(scores[active], study.hist[active], color="#123e63")
    axis.set(title="Распределение результатов по всем настройкам",
             xlabel="Число правильно распознанных WAV", ylabel="Число вариантов")
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    finish(fig, "04-score-distribution.png")


def save_report(study, source, destination):
    best = study.top[0]
    tested = len(study.manifest.files)
    catalog = study.manifest
    best_detail = study.per_file(best)
    if study.baseline:
        base_detail = study.per_file(study.baseline)
    else:
        base_detail = []

    headers = ("mel", "mfcc", "mask", "features", "correct", "macro_accuracy", "mean_margin", "min_margin")
    write_tsv(destination / "top.tsv", headers, map(config_cells, study.top))
    mask_rows = sorted((row for row in study.best_mask if row is not None), key=Result.rank, reverse=True)
    write_tsv(destination / "masks.tsv", (*headers, "pairs_tested", "mean_macro_over_pairs", "mean_margin_over_pairs"),
              ((*config_cells(row), int(study.mask_count[row.mask]),
                study.mask_sum[row.mask, 0] / study.mask_count[row.mask],
                study.mask_sum[row.mask, 2] / study.mask_count[row.mask]) for row in mask_rows))
    write_tsv(destination / "correlations.tsv", ("parameter", *CORR_LABELS),
              ((label, *("" if np.isnan(x) else round(float(x), 6) for x in values))
               for label, values in zip(CORR_LABELS, study.correlations())))
    write_tsv(destination / "effects.tsv", ("feature", "pairs", "delta_macro_pp", "delta_micro_pp",
                                           "delta_mean_margin", "delta_min_margin"),
              ((label, count, 100 * x[0], 100 * x[1], x[2], x[3])
               for label, count, x in zip(FLAGS, study.effect_count, study.paired_effects()) if count))
    write_tsv(destination / "files.tsv", ("file", "expected", "winner", "correct", "margin",
                                         "baseline_winner", "baseline_correct", "baseline_margin"),
              ((*entry, *(base_detail[i][2:] if base_detail else ("", "", "")))
               for i, entry in enumerate(best_detail)))

    quantile = lambda p: int(np.searchsorted(np.cumsum(study.hist), max(1, int(np.ceil(p * study.n)))))
    avg_correct = float(study.hist @ np.arange(tested + 1) / study.n)
    hits = Counter(expected for _, expected, _, correct, _ in best_detail if correct)
    base_hits = Counter(expected for _, expected, _, correct, _ in base_detail if correct)
    trials = Counter(expected for _, expected, *_ in best_detail)
    pct = lambda x: f"{100 * x:.2f}%"
    summary = (
        f"{best.mel} Mel / {best.mfcc} MFCC · маска {best.mask} · {feature_names(best.mask)}"
    )

    def table(headers, rows):
        def row(values, tag="td"):
            return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"
        return ("<table><thead>" + row(headers, "th") + "</thead><tbody>" +
                "".join(map(row, rows)) + "</tbody></table>")

    baseline = "Базовая строка 30 Mel / 13 MFCC со всеми галочками отсутствует в TSV."
    if study.baseline:
        std = study.baseline
        baseline = (f"Базовый режим 30 Mel / 13 MFCC со всеми галочками: "
                    f"{std.correct}/{tested}, макроточность {pct(std.macro)}, "
                    f"средний отрыв {std.margin:+.3f}, минимум {std.minimum:+.3f}.")
    mfcc_control = ""
    if study.mfcc_only:
        plain = study.mfcc_only
        mfcc_control = (f"<p>Только MFCC при 30 Mel / 13 MFCC · {plain.correct}/{tested} · "
                        f"макроточность {pct(plain.macro)} · средний отрыв {plain.margin:+.3f} · "
                        f"минимум {plain.minimum:+.3f}.</p>")
    mask_summary = ""
    if study.n == TOTAL:
        average_by_mask = study.mask_sum[:, 0] / study.mask_count
        most_consistent = int(np.argmax(average_by_mask))
        perfect_masks = sum(row.correct == tested for row in mask_rows)
        mask_summary = (f"<p>{perfect_masks:,} масок распознают все WAV хотя бы при одной паре Mel/MFCC. "
                        f"Лучшая средняя макроточность по всем 465 парам у маски {most_consistent} "
                        f"({escape(feature_names(most_consistent))}) · {pct(average_by_mask[most_consistent])}.</p>")
    omissions = ""
    if catalog.singletons:
        names = ", ".join(f"{name} · {file}" for name, file in catalog.singletons)
        omissions = (f"<p>Без отдельной проверки из-за одной записи: {escape(names)}. "
                     "Эти записи участвовали в построении профилей соперников.</p>")
    partial = "" if study.n == TOTAL else "<p class='warning'>Перебор не завершён. Рейтинг и графики относятся к сохранённым строкам.</p>"
    graphs = (
        ("01-mel-mfcc.png", "Лучшие пары Mel и MFCC"),
        ("02-feature-effects.png", "Парные эффекты признаков"),
        ("03-correlations.png", "Корреляции Пирсона"),
        ("04-score-distribution.png", "Распределение по точности"),
    )
    graphics = "".join(f'<figure><img src="{file}" alt="{label}"><figcaption>{label}</figcaption></figure>'
                       for file, label in graphs)
    raw_links = " · ".join(f'<a href="{name}.tsv">{label}</a>' for name, label in (
        ("top", "Топ-30"), ("masks", "Все маски"), ("files", "Предсказания по WAV"),
        ("effects", "Парные эффекты"), ("correlations", "Корреляции")
    ))
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Статистика Noise Lab {catalog.version}</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f1f5f7;color:#162739;font:16px/1.53 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:35px 20px 55px}} header,section{{background:#fff;border:1px solid #dfe7ed;
border-radius:13px;padding:20px 24px;margin:0 0 16px}} h1,h2{{line-height:1.18;margin:0 0 12px}} p{{margin:9px 0}}
a{{color:#125f78}} table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{text-align:left;padding:7px;
border-bottom:1px solid #dfe7ed}} th{{background:#edf4f7}} .scroll{{overflow:auto}} .grid{{display:grid;
grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:15px}} figure{{margin:0}} img{{width:100%}}
figcaption{{color:#415568;font-size:14px}} .warning{{color:#875126}} .note{{color:#465a6a}} .big{{font-size:21px}}
</style>
<main><header><h1>Статистика Noise Lab {catalog.version}</h1>
<p>{escape(source.name)} · {study.n:,}/{TOTAL:,} настроек · {tested} из {catalog.catalog_count} WAV проверено ·
{len(trials)} говорящих в оценке · {WEIGHTING[catalog.weighting]}</p>{partial}
<p class="big"><strong>{escape(summary)}</strong></p>
<p>{best.correct}/{tested} правильных · макроточность <strong>{pct(best.macro)}</strong> ·
средний отрыв {best.margin:+.3f} · минимальный отрыв {best.minimum:+.3f}</p>
<p>{escape(baseline)}</p>{mfcc_control}<p>{raw_links}</p></header>
<section><h2>Сводные показатели</h2>
<p>Среднее по всем настройкам — {avg_correct:.2f} правильных WAV из {tested}. Медиана — {quantile(.5)}.
Половина центральных результатов лежит между {quantile(.25)} и {quantile(.75)} правильными WAV включительно.
Все WAV распознаны в {int(study.hist[-1]):,} настройках.</p>{mask_summary}
<p>Макроточность даёт каждому говорящему одинаковый вес. Микроточность считает все WAV с равным весом.
Рейтинг сначала учитывает макроточность, затем число правильных WAV, средний и минимальный отрыв.</p>
<div class="scroll">{table(("Mel", "MFCC", "Маска", "Галочки", "Верно", "Макро", "Сред. отрыв", "Мин. отрыв"),
    [(row.mel,row.mfcc,row.mask,feature_names(row.mask),f"{row.correct}/{tested}",
     pct(row.macro),f"{row.margin:+.3f}",f"{row.minimum:+.3f}") for row in study.top[:15]])}</div></section>
<section><h2>По говорящим</h2>{omissions}
{table(("Говорящий", "Лучшая настройка", "Базовый режим"),
       [(name, f"{hits[name]}/{trials[name]}", f"{base_hits[name]}/{trials[name]}" if base_detail else "—")
        for name in trials])}</section>
<section><h2>Графики</h2><div class="grid">{graphics}</div></section>
<section><h2>Интерпретация</h2>
<p>При каждой проверке соответствующий WAV исключён из нормировки и профилей. Порог отсутствует. Отрыв —
сходство с ожидаемым говорящим минус сходство с ближайшим соперником. Для сравнения галочек берутся пары с
одинаковыми Mel, MFCC и остальными признаками. Корреляции описательные. Похожие настройки используют одни и
те же записи, поэтому число настроек не является числом независимых наблюдений.</p>
<p>Рейтинг получен на этой базе. Для оценки переносимости лучшей настройки нужны записи, которые не участвовали
в подборе настроек. Состав каталога и отметки эталонов влияют на результат.</p></section></main></html>"""
    (destination / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Сводка и графики по TSV перебора базы Noise Lab.")
    parser.add_argument("tsv", type=Path, help="TSV, сохранённый кнопкой «Перебор базы…»")
    parser.add_argument("--output", type=Path, help="Каталог сводки и графиков")
    args = parser.parse_args()
    target = args.output or args.tsv.with_name(args.tsv.stem + " — анализ")
    try:
        generated = {"top.tsv", "masks.tsv", "correlations.tsv", "effects.tsv", "files.tsv"}
        original = args.tsv.resolve()
        if any(original == (target / filename).resolve() for filename in generated):
            raise ValueError("Выходная таблица совпадает с исходным TSV. Выберите другой каталог через --output.")
        with args.tsv.open(encoding="utf-8-sig", newline="") as source:
            study = Study(get_manifest(source))
            study.read(source)
        target.mkdir(parents=True, exist_ok=True)
        save_charts(study, target)
        save_report(study, args.tsv, target)
    except (OSError, ValueError, UnicodeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Проверено настроек: {study.n}/{TOTAL}. WAV на настройку: {len(study.manifest.files)}.")
    print(target / "index.html")


if __name__ == "__main__":
    main()

