/* Bars, vertical or horizontal, grouped or stacked, with animated switches between views.
   Geometry is computed along two axes, the band axis (categories) and the value axis,
   so one code path draws both orientations. */

import { S, text, tween, lerp, linearScale, linearTicks, fmt, decimals, vBarPath, hBarPath, toSvgPoint, clamp } from '../svg';
import { showTip, hideTip, placeTip, stepWithKeys, type TipRow } from './tooltip';
import type { BarSpec, BarView, Category, Chart } from './types';

interface Geometry {
	b0: number; // band-axis start of the bar, px
	size: number; // thickness, px
	v0: number; // value-axis baseline, px
	v1: number; // value-axis data end, px
}

interface Mark {
	el: SVGPathElement;
	hatch: SVGPathElement | null;
	geo: Geometry;
}

const DURATION = 650;
const MAX_THICKNESS = 24; // bars never fill their slot

let uid = 0;

export class BarChart implements Chart {
	private readonly spec: BarSpec;
	private readonly svg: SVGSVGElement;
	private readonly tip: HTMLElement;
	private readonly take: HTMLElement | null;
	private readonly vertical: boolean;
	private readonly hatchId: string;
	private readonly gAxis: SVGGElement;
	private readonly gHover: SVGGElement;
	private readonly gBars: SVGGElement;
	private readonly gRefs: SVGGElement;
	private readonly gLabels: SVGGElement;
	private readonly gCats: SVGGElement;
	private readonly hoverBand: SVGRectElement;
	private readonly marks = new Map<string, Mark>();
	private view: BarView;
	private categories: Category[];
	private valueScale: (v: number) => number;
	private cancel: () => void = () => {};
	private readonly keys: { set(i: number | null): void };

	constructor(root: HTMLElement, spec: BarSpec) {
		this.spec = spec;
		this.svg = root.querySelector('svg')!;
		this.tip = root.querySelector('.g-tip')!;
		this.take = root.closest('.g-fig')?.querySelector('.g-take') ?? null;
		this.vertical = spec.orientation === 'vertical';
		this.hatchId = `g-hatch-${++uid}`;

		const defs = S('defs', {}, this.svg);
		const pattern = S('pattern', { id: this.hatchId, patternUnits: 'userSpaceOnUse', width: 6, height: 6, patternTransform: 'rotate(45)' }, defs);
		S('line', { x1: 0, y1: 0, x2: 0, y2: 6, class: 'hatch-line' }, pattern);

		this.gAxis = S('g', {}, this.svg);
		this.gHover = S('g', {}, this.svg);
		this.hoverBand = S('rect', { class: 'band-hover', rx: 6 }, this.gHover);
		this.gBars = S('g', {}, this.svg);
		this.gRefs = S('g', {}, this.svg);
		this.gLabels = S('g', {}, this.svg);
		this.gCats = S('g', {}, this.svg);
		S('text', { x: 0, y: 0, class: 'axis-title' }, this.gAxis);

		this.view = spec.views[0];
		this.categories = this.view.categories ?? spec.categories;
		this.valueScale = this.makeScale(this.view);
		this.drawAxis(null);
		this.drawCategories();
		this.drawMarks(false);
		this.drawRefs();
		this.updateTake();

		this.svg.setAttribute('tabindex', '0');
		this.svg.setAttribute('role', 'img');
		this.svg.setAttribute('aria-label', spec.label);
		this.bindPointer();
		this.keys = stepWithKeys(this.svg, () => this.categories.length, this.vertical ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'], (i) =>
			this.hover(i),
		);
	}

	setView(key: string) {
		const next = this.spec.views.find((v) => v.key === key);
		if (!next || next === this.view) return;
		const oldScale = this.valueScale;
		this.view = next;
		this.categories = next.categories ?? this.spec.categories;
		this.valueScale = this.makeScale(next);
		this.hover(null);
		this.drawAxis(oldScale);
		this.drawCategories();
		this.drawMarks(true);
		this.drawRefs();
		this.updateTake();
	}

	private get unit() {
		return this.view.unit ?? this.spec.unit;
	}
	private get digits() {
		return this.view.digits ?? this.spec.digits;
	}

	/* ---------- geometry ---------- */

	private get plot() {
		const { width: W, height: H, margin: M } = this.spec;
		return { x0: M.l, x1: W - M.r, y0: M.t, y1: H - M.b };
	}

	private makeScale(view: BarView) {
		const p = this.plot;
		const min = view.min ?? 0;
		return this.vertical ? linearScale(min, view.max, p.y1, p.y0) : linearScale(min, view.max, p.x0, p.x1);
	}

	/** Start and length of category i along the band axis. */
	private band(i: number) {
		const p = this.plot;
		const [a, b] = this.vertical ? [p.x0, p.x1] : [p.y0, p.y1];
		const size = (b - a) / this.categories.length;
		return { start: a + i * size, size };
	}

	private targets(): Map<string, Geometry> {
		const out = new Map<string, Geometry>();
		const nSeries = this.spec.series.length;
		this.categories.forEach((cat, ci) => {
			const { start, size } = this.band(ci);
			const values = this.valuesOf(cat);
			if (this.spec.stacked) {
				const thick = Math.min(MAX_THICKNESS * 1.6, size * 0.62);
				let acc = 0;
				values.forEach((v, si) => {
					if (v == null) return;
					out.set(`${cat.key}|${si}`, { b0: start + (size - thick) / 2, size: thick, v0: this.valueScale(acc), v1: this.valueScale(acc + v) });
					acc += v;
				});
			} else {
				const group = size * 0.72;
				const thick = Math.min(MAX_THICKNESS, group / nSeries);
				const first = start + (size - thick * nSeries) / 2;
				values.forEach((v, si) => {
					if (v == null) return;
					out.set(`${cat.key}|${si}`, { b0: first + si * thick, size: thick, v0: this.valueScale(0), v1: this.valueScale(v) });
				});
			}
		});
		return out;
	}

	private valuesOf(cat: Category): (number | null)[] {
		const ci = this.indexInView(cat.key);
		return ci < 0 ? [] : this.view.values[ci];
	}

	/** Values are indexed by the view's own category order when it has one. */
	private indexInView(catKey: string) {
		const list = this.view.categories ?? this.spec.categories;
		return list.findIndex((c) => c.key === catKey);
	}

	private pathOf(g: Geometry) {
		return this.vertical ? vBarPath(g.b0, g.size, g.v0, g.v1) : hBarPath(g.b0, g.size, g.v0, g.v1);
	}

	/* ---------- drawing ---------- */

	private drawMarks(animate: boolean) {
		this.cancel();
		const targets = this.targets();
		const from = new Map<string, Geometry>();
		const gone: string[] = [];

		// Marks that leave shrink to their baseline; new ones grow from it
		for (const [key, mark] of this.marks) {
			from.set(key, mark.geo);
			if (!targets.has(key)) gone.push(key);
		}
		for (const [key, geo] of targets) {
			if (!this.marks.has(key)) {
				const [catKey, si] = key.split('|');
				const cls = this.markClass(catKey, +si);
				const el = S('path', { class: `bar ${cls}` }, this.gBars);
				const hatch = this.spec.series[+si]?.hatch ? S('path', { class: 'bar-hatch', fill: `url(#${this.hatchId})` }, this.gBars) : null;
				this.marks.set(key, { el, hatch, geo });
				from.set(key, { ...geo, v1: geo.v0 });
			} else {
				const [catKey, si] = key.split('|');
				this.marks.get(key)!.el.setAttribute('class', `bar ${this.markClass(catKey, +si)}`);
			}
		}
		const goneTargets = new Map(gone.map((k) => [k, { ...from.get(k)!, v1: from.get(k)!.v0 }]));

		const frame = (t: number) => {
			for (const [key, mark] of this.marks) {
				const a = from.get(key)!, b = targets.get(key) ?? goneTargets.get(key)!;
				const g = { b0: lerp(a.b0, b.b0, t), size: lerp(a.size, b.size, t), v0: lerp(a.v0, b.v0, t), v1: lerp(a.v1, b.v1, t) };
				mark.geo = g;
				const d = this.pathOf(g);
				mark.el.setAttribute('d', d);
				mark.hatch?.setAttribute('d', d);
			}
			if (t >= 1) {
				for (const key of gone) {
					this.marks.get(key)!.el.remove();
					this.marks.get(key)!.hatch?.remove();
					this.marks.delete(key);
				}
				this.drawValueLabels();
			}
		};
		this.gLabels.textContent = '';
		this.cancel = animate ? tween(DURATION, frame) : (frame(1), () => {});
	}

	/** A series marked byCategory wears its category's colour; if no series is, the category colours all. */
	private markClass(catKey: string, si: number) {
		const cat = this.categories.find((c) => c.key === catKey) ?? this.spec.categories.find((c) => c.key === catKey);
		const series = this.spec.series[si];
		const anyByCategory = this.spec.series.some((s) => s.byCategory);
		if (cat?.cls && (series.byCategory || !anyByCategory)) return cat.cls;
		return series.cls;
	}

	private drawValueLabels() {
		this.gLabels.textContent = '';
		const { labels } = this.spec;
		const { digits, unit } = this;
		if (labels === 'none') return;
		this.categories.forEach((cat) => {
			if (labels === 'focus' && !cat.focus) return;
			const values = this.valuesOf(cat);
			if (this.spec.stacked || labels === 'totals') {
				const total = values.reduce<number>((s, v) => s + (v ?? 0), 0);
				const last = [...values.keys()].reverse().find((si) => values[si] != null);
				const g = last === undefined ? null : this.marks.get(`${cat.key}|${last}`)?.geo;
				if (g) this.valueLabel(g, total, digits, unit);
			} else {
				values.forEach((v, si) => {
					const g = this.marks.get(`${cat.key}|${si}`)?.geo;
					if (g && v != null && !this.labelCollides(cat.key, si, g, v)) this.valueLabel(g, v, digits, unit);
				});
			}
		});
	}

	/**
	 * A value label wider than its bar would sit over a taller neighbour in the same group:
	 * then it is left out, and the tooltip and the data table carry the value.
	 */
	private labelCollides(catKey: string, si: number, g: Geometry, value: number) {
		const chars = (fmt(value, this.digits) + (this.unit ? ' ' + this.unit : '')).length;
		const half = (chars * 7.2) / 2;
		if (this.vertical) {
			const cx = g.b0 + g.size / 2, top = Math.min(g.v0, g.v1);
			return this.spec.series.some((_, other) => {
				if (other === si) return false;
				const o = this.marks.get(`${catKey}|${other}`)?.geo;
				if (!o) return false;
				const overlaps = o.b0 < cx + half && o.b0 + o.size > cx - half;
				return overlaps && Math.min(o.v0, o.v1) < top - 2;
			});
		}
		// Horizontal labels sit past the bar end: they collide with a longer bar just below or above
		const end = Math.max(g.v0, g.v1);
		return this.spec.series.some((_, other) => {
			if (other === si) return false;
			const o = this.marks.get(`${catKey}|${other}`)?.geo;
			return !!o && Math.max(o.v0, o.v1) > end + 6 && Math.abs(o.b0 - g.b0) < 14;
		});
	}

	private valueLabel(g: Geometry, value: number, digits: number, unit: string) {
		const label = fmt(value, digits) + (unit ? '\u2009' + unit : '');
		if (this.vertical) {
			const y = Math.min(g.v0, g.v1) - 6;
			text(this.gLabels, g.b0 + g.size / 2, y, label, 'val', 'middle');
		} else {
			const x = Math.max(g.v0, g.v1) + 6;
			text(this.gLabels, x, g.b0 + g.size / 2 + 4, label, 'val', 'start');
		}
	}

	private drawCategories() {
		this.gCats.textContent = '';
		const p = this.plot;
		this.categories.forEach((cat, ci) => {
			const { start, size } = this.band(ci);
			const lines = cat.label.split('\n');
			const cls = 'cat' + (cat.focus ? ' is-focus' : '');
			if (this.vertical) {
				lines.forEach((line, li) => text(this.gCats, start + size / 2, p.y1 + 18 + li * 15, line, cls, 'middle'));
			} else {
				const mid = start + size / 2 + 4 - ((lines.length - 1) * 14) / 2;
				lines.forEach((line, li) => text(this.gCats, p.x0 - 10, mid + li * 14, line, cls, 'end'));
			}
		});
	}

	/** Gridlines and ticks keyed by value: shared ticks glide to their new place, others fade. */
	private drawAxis(oldScale: ((v: number) => number) | null) {
		const p = this.plot;
		const ticks = linearTicks(this.view.max, this.spec.ticks ?? 5, this.view.min ?? 0);
		const title = this.gAxis.querySelector('.axis-title')!;
		title.textContent = this.view.valueTitle ?? this.spec.valueTitle;
		if (this.vertical) {
			title.setAttribute('x', String(p.x0));
			title.setAttribute('y', String(p.y0 - 14));
			title.setAttribute('text-anchor', 'start');
		} else {
			title.setAttribute('x', String(p.x1));
			title.setAttribute('y', String(p.y1 + 34));
			title.setAttribute('text-anchor', 'end');
		}
		for (const old of this.gAxis.querySelectorAll('g.tick-g')) old.remove();
		const digits = decimals((ticks[1] ?? 1) - (ticks[0] ?? 0));
		for (const v of ticks) {
			const g = S('g', { class: 'tick-g' }, this.gAxis);
			const isZero = Math.abs(v) < 1e-12;
			if (this.vertical) {
				S('line', { x1: p.x0, x2: p.x1, y1: 0, y2: 0, class: isZero ? 'baseline' : 'gridline' }, g);
				text(g, p.x0 - 8, 4, fmt(v, digits), 'tick', 'end');
			} else {
				S('line', { x1: 0, x2: 0, y1: p.y0, y2: p.y1, class: isZero ? 'baseline' : 'gridline' }, g);
				text(g, 0, p.y1 + 16, fmt(v, digits), 'tick', 'middle');
			}
			const place = (scale: (v: number) => number) =>
				g.setAttribute('transform', this.vertical ? `translate(0,${scale(v)})` : `translate(${scale(v)},0)`);
			if (oldScale) {
				const a = oldScale(v), b = this.valueScale(v);
				tween(DURATION, (t) => g.setAttribute('transform', this.vertical ? `translate(0,${lerp(a, b, t)})` : `translate(${lerp(a, b, t)},0)`));
			} else {
				place(this.valueScale);
			}
		}
	}

	private drawRefs() {
		this.gRefs.textContent = '';
		const p = this.plot;
		for (const ref of this.view.refs ?? []) {
			const v = this.valueScale(ref.value);
			if (this.vertical) {
				S('line', { x1: p.x0, x2: p.x1, y1: v, y2: v, class: 'refline' }, this.gRefs);
				text(this.gRefs, p.x1, v - 6, ref.label, 'note', 'end');
			} else {
				S('line', { x1: v, x2: v, y1: p.y0, y2: p.y1, class: 'refline' }, this.gRefs);
				text(this.gRefs, v + 5, p.y0 + 10, ref.label, 'note', 'start');
			}
		}
	}

	private updateTake() {
		if (this.take && this.view.take !== undefined) this.take.innerHTML = this.view.take;
	}

	/* ---------- hover layer ---------- */

	private bindPointer() {
		const onMove = (e: PointerEvent) => {
			const pt = toSvgPoint(this.svg, e);
			const p = this.plot;
			const inside = pt.x >= p.x0 - 6 && pt.x <= p.x1 + 6 && pt.y >= p.y0 - 20 && pt.y <= p.y1 + 30;
			if (!inside && this.vertical) return this.hover(null);
			const pos = this.vertical ? pt.x : pt.y;
			const [a, b] = this.vertical ? [p.x0, p.x1] : [p.y0, p.y1];
			if (pos < a || pos > b) return this.hover(null);
			const i = clamp(Math.floor(((pos - a) / (b - a)) * this.categories.length), 0, this.categories.length - 1);
			this.keys.set(i);
			this.hover(i);
		};
		this.svg.addEventListener('pointermove', onMove);
		this.svg.addEventListener('pointerdown', onMove);
		this.svg.addEventListener('pointerleave', () => this.hover(null));
	}

	private hover(i: number | null) {
		if (i === null || i >= this.categories.length) {
			this.hoverBand.classList.remove('on');
			hideTip(this.tip);
			return;
		}
		const p = this.plot;
		const { start, size } = this.band(i);
		if (this.vertical) {
			Object.entries({ x: start + 3, y: p.y0 - 4, width: size - 6, height: p.y1 - p.y0 + 4 }).forEach(([k, v]) => this.hoverBand.setAttribute(k, String(v)));
		} else {
			Object.entries({ x: p.x0 - 4, y: start + 1, width: p.x1 - p.x0 + 8, height: size - 2 }).forEach(([k, v]) => this.hoverBand.setAttribute(k, String(v)));
		}
		this.hoverBand.classList.add('on');

		const cat = this.categories[i];
		const ci = this.indexInView(cat.key);
		const rows: TipRow[] = this.view.tips?.[ci] ??
			this.spec.series
				.map((s, si) => ({ s, si, v: this.view.values[ci]?.[si] }))
				.filter(({ v }) => v != null)
				.map(({ s, v, si }) => ({ cls: this.markClass(cat.key, si), value: fmt(v as number, this.digits) + (this.unit ? '\u2009' + this.unit : ''), name: s.label, dashed: s.dashed }));
		let foot = this.view.tipFoot?.[ci] ?? '';
		if (!foot && this.spec.stacked) {
			const total = (this.view.values[ci] ?? []).reduce<number>((s, v) => s + (v ?? 0), 0);
			foot = `total ${fmt(total, this.digits)}${this.unit ? '\u2009' + this.unit : ''}`;
		}
		showTip(this.tip, cat.label.replace('\n', ' '), rows, foot);
		const anchor = this.vertical ? { x: start + size / 2, y: (p.y0 + p.y1) / 2 } : { x: (p.x0 + p.x1) / 2, y: start + size / 2 };
		placeTip(this.tip, this.svg, anchor.x, anchor.y);
	}
}
