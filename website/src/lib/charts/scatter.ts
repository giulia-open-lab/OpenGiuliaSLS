/* Labelled points on two linear axes, gliding to their new place when the view changes.
   Optional guides are straight lines y = x + c, drawn with their name. */

import { S, text, tween, lerp, linearScale, fmt, decimals, toSvgPoint } from '../svg';
import { showTip, hideTip, placeTip } from './tooltip';
import type { Chart, ScatterPoint, ScatterSpec, ScatterView } from './types';

const DURATION = 650;

interface Drawn {
	dot: SVGCircleElement;
	label: SVGTextElement;
	x: number;
	y: number;
}

export class ScatterChart implements Chart {
	private readonly spec: ScatterSpec;
	private readonly svg: SVGSVGElement;
	private readonly tip: HTMLElement;
	private readonly take: HTMLElement | null;
	private readonly X: (v: number) => number;
	private readonly Y: (v: number) => number;
	private readonly drawn = new Map<string, Drawn>();
	private view: ScatterView;
	private cancel: () => void = () => {};

	constructor(root: HTMLElement, spec: ScatterSpec) {
		this.spec = spec;
		this.svg = root.querySelector('svg')!;
		this.tip = root.querySelector('.g-tip')!;
		this.take = root.closest('.g-fig')?.querySelector('.g-take') ?? null;
		const { width: W, height: H, margin: M } = spec;
		this.X = linearScale(spec.xMin ?? 0, spec.xMax, M.l, W - M.r);
		this.Y = linearScale(spec.yMin, spec.yMax, H - M.b, M.t);
		this.drawAxes();
		const gPoints = S('g', {}, this.svg);
		this.view = spec.views[0];
		for (const p of this.view.points) {
			const dot = S('circle', { r: p.focus ? 8 : 6.5, class: `dot ${p.cls}` }, gPoints);
			const label = text(gPoints, 0, 0, p.label, p.focus ? 'cat is-focus' : 'note', p.anchor ?? 'start');
			this.drawn.set(p.key, { dot, label, x: p.x, y: p.y });
		}
		this.place(1, new Map());
		this.svg.setAttribute('tabindex', '0');
		this.bindPointer();
		this.updateTake();
	}

	setView(key: string) {
		const next = this.spec.views.find((v) => v.key === key);
		if (!next || next === this.view) return;
		const from = new Map([...this.drawn].map(([k, d]) => [k, { x: d.x, y: d.y }]));
		this.view = next;
		hideTip(this.tip);
		this.cancel();
		this.cancel = tween(DURATION, (t) => this.place(t, from));
		this.updateTake();
	}

	private place(t: number, from: Map<string, { x: number; y: number }>) {
		for (const p of this.view.points) {
			const d = this.drawn.get(p.key)!;
			const a = from.get(p.key) ?? p;
			d.x = lerp(a.x, p.x, t);
			d.y = lerp(a.y, p.y, t);
			const cx = this.X(d.x), cy = this.Y(d.y);
			d.dot.setAttribute('cx', String(cx));
			d.dot.setAttribute('cy', String(cy));
			d.label.setAttribute('x', String(cx + (p.dx ?? 11)));
			d.label.setAttribute('y', String(cy + (p.dy ?? 4)));
		}
	}

	private drawAxes() {
		const { width: W, height: H, margin: M, xTicks, yTicks, guides } = this.spec;
		const g = S('g', {}, this.svg);
		const xd = decimals((xTicks[1] ?? 1) - (xTicks[0] ?? 0)), yd = decimals((yTicks[1] ?? 1) - (yTicks[0] ?? 0));
		for (const v of yTicks) {
			S('line', { x1: M.l, x2: W - M.r, y1: this.Y(v), y2: this.Y(v), class: 'gridline' }, g);
			text(g, M.l - 8, this.Y(v) + 4, fmt(v, yd), 'tick', 'end');
		}
		for (const v of xTicks) {
			S('line', { x1: this.X(v), x2: this.X(v), y1: M.t, y2: H - M.b, class: 'gridline' }, g);
			text(g, this.X(v), H - M.b + 18, fmt(v, xd), 'tick', 'middle');
		}
		text(g, W - M.r, H - M.b + 38, this.spec.xTitle, 'axis-title', 'end');
		text(g, M.l, M.t - 14, this.spec.yTitle, 'axis-title', 'start');
		// Guides y = x + c, clipped to the plot box
		for (const guide of guides ?? []) {
			const x0 = Math.max(this.spec.xMin ?? 0, this.spec.yMin - guide.c), x1 = Math.min(this.spec.xMax, this.spec.yMax - guide.c);
			if (x1 <= x0) continue;
			S('line', { x1: this.X(x0), y1: this.Y(x0 + guide.c), x2: this.X(x1), y2: this.Y(x1 + guide.c), class: 'refline', style: 'stroke-width: 1; opacity: .7' }, g);
			text(g, this.X(x1) - 4, this.Y(x1 + guide.c) + 14, guide.label, 'note', 'end');
		}
	}

	private bindPointer() {
		const onMove = (e: PointerEvent) => {
			const pt = toSvgPoint(this.svg, e);
			let best: ScatterPoint | null = null, bestD = 22;
			for (const p of this.view.points) {
				const d = Math.hypot(this.X(p.x) - pt.x, this.Y(p.y) - pt.y);
				if (d < bestD) (best = p), (bestD = d);
			}
			this.hover(best);
		};
		this.svg.addEventListener('pointermove', onMove);
		this.svg.addEventListener('pointerdown', onMove);
		this.svg.addEventListener('pointerleave', () => this.hover(null));
		let k = -1;
		this.svg.addEventListener('keydown', (e) => {
			if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
			const n = this.view.points.length;
			k = (k + (e.key === 'ArrowRight' ? 1 : -1) + n) % n;
			this.hover(this.view.points[k]);
			e.preventDefault();
		});
		this.svg.addEventListener('blur', () => this.hover(null));
	}

	private hover(p: ScatterPoint | null) {
		for (const [key, d] of this.drawn) d.dot.style.strokeWidth = p && key === p.key ? '3' : '';
		if (!p) return hideTip(this.tip);
		showTip(this.tip, p.label, p.tip ?? []);
		placeTip(this.tip, this.svg, this.X(p.x), this.Y(p.y));
	}

	private updateTake() {
		if (this.take && this.view.take !== undefined) this.take.innerHTML = this.view.take;
	}
}
