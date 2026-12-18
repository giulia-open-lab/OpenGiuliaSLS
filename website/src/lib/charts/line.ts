/* One or more lines over a numeric x axis, with a crosshair that snaps to the nearest x. */

import { S, text, tween, linearScale, fmt, toSvgPoint, clamp } from '../svg';
import { showTip, hideTip, placeTip, stepWithKeys, type TipRow } from './tooltip';
import type { Chart, LineSpec } from './types';

const hour = (h: number) => String(h % 24).padStart(2, '0') + ':00';
let uid = 0;

export class LineChart implements Chart {
	private readonly spec: LineSpec;
	private readonly svg: SVGSVGElement;
	private readonly tip: HTMLElement;
	private readonly gCross: SVGGElement;
	private readonly X: (v: number) => number;
	private readonly Y: (v: number) => number;

	constructor(root: HTMLElement, spec: LineSpec) {
		this.spec = spec;
		this.svg = root.querySelector('svg')!;
		this.tip = root.querySelector('.g-tip')!;
		const { width: W, height: H, margin: M } = spec;
		this.X = linearScale(spec.x[0], spec.x[spec.x.length - 1], M.l, W - M.r);
		this.Y = linearScale(0, spec.yMax, H - M.b, M.t);

		const gAxis = S('g', {}, this.svg);
		for (const v of spec.yTicks) {
			S('line', { x1: M.l, x2: W - M.r, y1: this.Y(v), y2: this.Y(v), class: v === 0 ? 'baseline' : 'gridline' }, gAxis);
			text(gAxis, M.l - 8, this.Y(v) + 4, fmt(v) + spec.yUnit, 'tick', 'end');
		}
		for (const v of spec.xTicks) {
			const anchor = v === spec.x[0] ? 'start' : v === spec.x[spec.x.length - 1] ? 'end' : 'middle';
			text(gAxis, this.X(v), H - M.b + 18, spec.xFormat === 'hour' ? hour(v) : fmt(v), 'tick', anchor);
		}

		const gMarks = S('g', {}, this.svg);
		for (const m of spec.marks ?? []) {
			S('line', { x1: this.X(m.x), x2: this.X(m.x), y1: M.t, y2: H - M.b, class: 'refline' }, gMarks);
			text(gMarks, this.X(m.x) + 6, M.t + 12, m.label, 'note', 'start');
		}

		const clipId = `g-line-clip-${++uid}`;
		const clipRect = S('rect', { x: 0, y: 0, width: W, height: H }, S('clipPath', { id: clipId }, S('defs', {}, this.svg)));
		const gData = S('g', { 'clip-path': `url(#${clipId})` }, this.svg);
		for (const s of spec.series) {
			const pts = s.values.map((v, i) => `${this.X(spec.x[i]).toFixed(1)},${this.Y(v).toFixed(1)}`);
			if (s.area) S('path', { d: `M${this.X(spec.x[0])},${this.Y(0)}L${pts.join('L')}L${this.X(spec.x[spec.x.length - 1])},${this.Y(0)}Z`, class: `area ${s.cls}` }, gData);
			S('path', { d: 'M' + pts.join('L'), class: `line ${s.cls}${s.dashed ? ' dashed' : ''}`, style: 'fill: none' }, gData);
		}
		// Draw-in from the left on first view; the final frame is guaranteed under reduced motion
		const observer = new IntersectionObserver((entries) => {
			if (!entries.some((e) => e.isIntersecting)) return;
			observer.disconnect();
			tween(1400, (t) => clipRect.setAttribute('width', String(M.l + (W - M.l) * t)));
		});
		clipRect.setAttribute('width', String(M.l));
		observer.observe(this.svg);

		this.gCross = S('g', {}, this.svg);
		this.svg.setAttribute('tabindex', '0');
		const keys = stepWithKeys(this.svg, () => spec.x.length, ['ArrowLeft', 'ArrowRight'], (i) => this.cross(i));
		const onMove = (e: PointerEvent) => {
			const pt = toSvgPoint(this.svg, e);
			let best = 0;
			spec.x.forEach((x, i) => {
				if (Math.abs(this.X(x) - pt.x) < Math.abs(this.X(spec.x[best]) - pt.x)) best = i;
			});
			keys.set(best);
			this.cross(clamp(best, 0, spec.x.length - 1));
		};
		this.svg.addEventListener('pointermove', onMove);
		this.svg.addEventListener('pointerdown', onMove);
		this.svg.addEventListener('pointerleave', () => this.cross(null));
	}

	setView() {}

	private cross(i: number | null) {
		this.gCross.textContent = '';
		if (i === null) return hideTip(this.tip);
		const { height: H, margin: M } = this.spec;
		const x = this.X(this.spec.x[i]);
		S('line', { x1: x, x2: x, y1: M.t, y2: H - M.b, class: 'crossline' }, this.gCross);
		const rows: TipRow[] = [];
		for (const s of this.spec.series) {
			S('circle', { cx: x, cy: this.Y(s.values[i]), r: 5.5, class: `dot ${s.cls}` }, this.gCross);
			rows.push({ cls: s.cls, value: fmt(s.values[i], 1) + this.spec.yUnit, name: s.label, dashed: s.dashed });
		}
		for (const e of this.spec.extra ?? []) rows.push({ cls: 'base-2', value: fmt(e.values[i]) + (e.unit ? '\u2009' + e.unit : ''), name: e.label });
		const title = this.spec.xFormat === 'hour' ? hour(this.spec.x[i]) : fmt(this.spec.x[i]);
		showTip(this.tip, title, rows);
		placeTip(this.tip, this.svg, x, (M.t + H - M.b) / 2);
	}
}
