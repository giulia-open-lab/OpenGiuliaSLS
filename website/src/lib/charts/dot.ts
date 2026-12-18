/* Rows of dots on a linear or log axis: a dumbbell when a row compares formats,
   a range (interquartile bar, median dot, cap tick) when a row is a distribution. */

import { S, text, tween, linearScale, logScale, linearTicks, decadeTicks, fmt, fmtDecade, decimals, toSvgPoint, clamp } from '../svg';
import { showTip, hideTip, placeTip, stepWithKeys, type TipRow } from './tooltip';
import type { Chart, DotRow, DotSpec, DotView } from './types';

const DURATION = 650;

export class DotChart implements Chart {
	private readonly spec: DotSpec;
	private readonly svg: SVGSVGElement;
	private readonly tip: HTMLElement;
	private readonly take: HTMLElement | null;
	private readonly gAxis: SVGGElement;
	private readonly gHover: SVGGElement;
	private readonly gRows: SVGGElement;
	private readonly hoverBand: SVGRectElement;
	private view: DotView;
	private scale: (v: number) => number;
	private readonly keys: { set(i: number | null): void };

	constructor(root: HTMLElement, spec: DotSpec) {
		this.spec = spec;
		this.svg = root.querySelector('svg')!;
		this.tip = root.querySelector('.g-tip')!;
		this.take = root.closest('.g-fig')?.querySelector('.g-take') ?? null;
		this.gAxis = S('g', {}, this.svg);
		this.gHover = S('g', {}, this.svg);
		this.hoverBand = S('rect', { class: 'band-hover', rx: 6 }, this.gHover);
		this.gRows = S('g', {}, this.svg);
		this.view = spec.views[0];
		this.scale = this.makeScale(this.view);
		this.draw(false);
		this.svg.setAttribute('tabindex', '0');
		this.bindPointer();
		this.keys = stepWithKeys(this.svg, () => this.view.rows.length, ['ArrowUp', 'ArrowDown'], (i) => this.hover(i));
	}

	setView(key: string) {
		const next = this.spec.views.find((v) => v.key === key);
		if (!next || next === this.view) return;
		this.view = next;
		this.scale = this.makeScale(next);
		this.hover(null);
		this.draw(true);
	}

	private get plot() {
		const { width: W, height: H, margin: M } = this.spec;
		return { x0: M.l, x1: W - M.r, y0: M.t, y1: H - M.b };
	}

	private makeScale(view: DotView) {
		const p = this.plot;
		return this.spec.scale === 'log' ? logScale(view.min, view.max, p.x0, p.x1) : linearScale(view.min, view.max, p.x0, p.x1);
	}

	private rowY(i: number) {
		const p = this.plot;
		const step = (p.y1 - p.y0) / this.view.rows.length;
		return { mid: p.y0 + step * (i + 0.5), step };
	}

	private draw(animate: boolean) {
		this.drawAxis();
		this.gRows.textContent = '';
		const p = this.plot;
		this.view.rows.forEach((row, i) => {
			const { mid } = this.rowY(i);
			const g = S('g', { class: 'row' }, this.gRows);
			const lines = row.label.split('\n');
			lines.forEach((line, li) => text(g, p.x0 - 12, mid + 4 + (li - (lines.length - 1) / 2) * 14, line, 'cat', 'end'));
			if (row.range) this.drawRange(g, row, mid);
			else this.drawDumbbell(g, row, mid);
			if (row.note) text(g, p.x1 + 8, mid + 4, row.note, 'note', 'start');
			if (animate) {
				g.style.opacity = '0';
				tween(DURATION, (t) => (g.style.opacity = String(t)));
			}
		});
		if (this.take && this.view.take !== undefined) this.take.innerHTML = this.view.take;
	}

	private drawDumbbell(g: SVGGElement, row: DotRow, y: number) {
		const xs = (row.values ?? []).map((v) => (v == null ? null : this.scale(v)));
		const present = xs.filter((x): x is number => x !== null);
		if (present.length > 1) S('line', { x1: Math.min(...present), x2: Math.max(...present), y1: y, y2: y, class: 'gridline', style: 'stroke: var(--g-axis); stroke-width: 2' }, g);
		xs.forEach((x, si) => {
			if (x === null) return;
			const s = this.spec.series[si];
			S('circle', { cx: x, cy: y, r: 6.5, class: `dot ${s.cls}` }, g);
		});
	}

	private drawRange(g: SVGGElement, row: DotRow, y: number) {
		const r = row.range!;
		const cls = row.cls ?? 'ink';
		const x1 = this.scale(r.q1), x3 = this.scale(r.q3), xm = this.scale(r.median), xc = this.scale(r.cap);
		S('line', { x1: x3, x2: xc, y1: y, y2: y, class: 'gridline', style: 'stroke: var(--g-axis); stroke-width: 2' }, g);
		S('line', { x1: xc, x2: xc, y1: y - 8, y2: y + 8, class: cls, style: 'stroke-width: 2' }, g);
		S('rect', { x: x1, y: y - 6, width: Math.max(1, x3 - x1), height: 12, rx: 4, class: cls }, g);
		S('circle', { cx: xm, cy: y, r: 6.5, style: 'fill: var(--g-surface); stroke: var(--g-ink-strong); stroke-width: 2' }, g);
		text(g, xm, y - 12, fmt(r.median, r.median < 10 ? 1 : 0), 'val', 'middle');
	}

	private drawAxis() {
		this.gAxis.textContent = '';
		const p = this.plot;
		const ticks = this.spec.scale === 'log' ? decadeTicks(this.view.min, this.view.max) : linearTicks(this.view.max, 5, this.view.min);
		const digits = this.spec.scale === 'log' ? 0 : decimals((ticks[1] ?? 1) - (ticks[0] ?? 0));
		for (const v of ticks) {
			const x = this.scale(v);
			S('line', { x1: x, x2: x, y1: p.y0, y2: p.y1, class: 'gridline' }, this.gAxis);
			text(this.gAxis, x, p.y1 + 18, this.spec.scale === 'log' ? fmtDecade(v) : fmt(v, digits), 'tick', 'middle');
		}
		text(this.gAxis, p.x1, p.y1 + 38, this.spec.valueTitle, 'axis-title', 'end');
	}

	private bindPointer() {
		const onMove = (e: PointerEvent) => {
			const pt = toSvgPoint(this.svg, e);
			const p = this.plot;
			if (pt.y < p.y0 || pt.y > p.y1) return this.hover(null);
			const i = clamp(Math.floor(((pt.y - p.y0) / (p.y1 - p.y0)) * this.view.rows.length), 0, this.view.rows.length - 1);
			this.keys.set(i);
			this.hover(i);
		};
		this.svg.addEventListener('pointermove', onMove);
		this.svg.addEventListener('pointerdown', onMove);
		this.svg.addEventListener('pointerleave', () => this.hover(null));
	}

	private hover(i: number | null) {
		if (i === null) {
			this.hoverBand.classList.remove('on');
			hideTip(this.tip);
			return;
		}
		const p = this.plot;
		const { mid, step } = this.rowY(i);
		Object.entries({ x: 4, y: mid - step / 2 + 1, width: this.spec.width - 8, height: step - 2 }).forEach(([k, v]) => this.hoverBand.setAttribute(k, String(v)));
		this.hoverBand.classList.add('on');
		const row = this.view.rows[i];
		const unit = this.spec.unit ? '\u2009' + this.spec.unit : '';
		const num = (v: number) => (v < 0.1 ? String(Number(v.toPrecision(2))) : fmt(v, v < 10 ? this.spec.digits : 0)) + unit;
		let rows: TipRow[];
		if (row.range) {
			const r = row.range;
			const cls = row.cls ?? 'ink';
			rows = [
				{ cls, value: num(r.median), name: 'median' },
				{ cls, value: `${num(r.q1)} – ${num(r.q3)}`, name: 'interquartile range' },
				{ cls, value: num(r.cap), name: 'cap (95th percentile)' },
			];
			if (r.mean !== undefined) rows.push({ cls, value: num(r.mean), name: 'mean after the cap' });
		} else {
			rows = this.spec.series
				.map((s, si) => ({ s, v: row.values?.[si] }))
				.filter(({ v }) => v != null)
				.map(({ s, v }) => ({ cls: s.cls, value: num(v as number), name: s.label }));
		}
		showTip(this.tip, row.label.replace('\n', ' '), rows, row.note ?? '');
		placeTip(this.tip, this.svg, (p.x0 + p.x1) / 2, mid);
	}
}

