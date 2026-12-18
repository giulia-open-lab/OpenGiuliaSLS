/* Small SVG and motion helpers shared by the charts, diagrams and scenes. */

export const NS = 'http://www.w3.org/2000/svg';

type Attrs = Record<string, string | number>;

/** Create an SVG element with attributes, appended to `parent` when given. */
export function S<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Attrs = {}, parent?: Element): SVGElementTagNameMap[K] {
	const el = document.createElementNS(NS, tag);
	for (const key in attrs) el.setAttribute(key, String(attrs[key]));
	if (parent) parent.appendChild(el);
	return el;
}

/** A text element at (x, y). */
export function text(parent: Element, x: number, y: number, content: string, cls = '', anchor = 'start'): SVGTextElement {
	const t = S('text', { x, y, class: cls, 'text-anchor': anchor }, parent);
	t.textContent = content;
	return t;
}

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const easeOut = (t: number) => 1 - Math.pow(1 - t, 3);
export const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Pointer position in the SVG's own units, so one viewBox unit stays one unit whatever the CSS size. */
export function toSvgPoint(svg: SVGSVGElement, e: PointerEvent | MouseEvent): DOMPoint {
	const m = svg.getScreenCTM();
	return new DOMPoint(e.clientX, e.clientY).matrixTransform(m ? m.inverse() : undefined);
}

/**
 * Run `frame(t)` with t from 0 to 1 over `ms` milliseconds, eased out.
 * Under reduced motion the final frame is drawn at once. Returns a cancel function.
 */
export function tween(ms: number, frame: (t: number) => void): () => void {
	if (reducedMotion() || ms <= 0) {
		frame(1);
		return () => {};
	}
	const t0 = performance.now();
	let id = 0;
	const step = (now: number) => {
		const t = Math.min(1, (now - t0) / ms);
		frame(easeOut(t));
		if (t < 1) id = requestAnimationFrame(step);
	};
	id = requestAnimationFrame(step);
	return () => cancelAnimationFrame(id);
}

/* ---------- Scales and ticks ---------- */

export type Scale = (v: number) => number;

export const linearScale = (d0: number, d1: number, r0: number, r1: number): Scale => (v) =>
	r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);

export const logScale = (d0: number, d1: number, r0: number, r1: number): Scale => {
	const l0 = Math.log10(d0), l1 = Math.log10(d1);
	return (v) => r0 + ((Math.log10(Math.max(v, d0)) - l0) / (l1 - l0)) * (r1 - r0);
};

/** Round tick values from 0 to `max` (inclusive), about `count` of them. */
export function linearTicks(max: number, count = 5, min = 0): number[] {
	const raw = (max - min) / count;
	const mag = Math.pow(10, Math.floor(Math.log10(raw)));
	const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => s >= raw) ?? raw;
	const ticks: number[] = [];
	for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
	return ticks;
}

/** Powers of ten covering [lo, hi]. */
export function decadeTicks(lo: number, hi: number): number[] {
	const ticks: number[] = [];
	for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) ticks.push(Math.pow(10, e));
	return ticks.filter((t) => t >= lo * 0.999 && t <= hi * 1.001);
}

/* ---------- Number formatting ---------- */

/** Fixed digits with an English thousands separator: 2926 -> "2,926". */
export function fmt(v: number, digits = 0): string {
	return v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Decimal places a tick step needs: 2.5 -> 1, 0.05 -> 2, 20 -> 0. */
export function decimals(step: number): number {
	const s = String(Number(step.toPrecision(6)));
	return s.includes('.') ? s.split('.')[1].length : 0;
}

/** A tick label for a log axis: 0.001, 0.01, 0.1, 1, 10, 100, 1,000. */
export function fmtDecade(v: number): string {
	return v >= 1 ? fmt(v) : String(Number(v.toPrecision(1)));
}

/* ---------- Bar shapes: 4px rounded data-end, square at the baseline ---------- */

/** Vertical bar between the baseline y0 and the data end y1 (either direction). */
export function vBarPath(x: number, w: number, y0: number, y1: number, r = 4): string {
	const h = y1 - y0;
	if (Math.abs(h) < 0.5 || w <= 0) return '';
	const rr = Math.min(r, Math.abs(h), w / 2);
	const dir = h < 0 ? 1 : -1; // where the rounded corner turns, seen from the data end
	return `M${x},${y0}V${y1 + dir * rr}Q${x},${y1} ${x + rr},${y1}H${x + w - rr}Q${x + w},${y1} ${x + w},${y1 + dir * rr}V${y0}Z`;
}

/** Horizontal bar between the baseline x0 and the data end x1. */
export function hBarPath(y: number, h: number, x0: number, x1: number, r = 4): string {
	const w = x1 - x0;
	if (Math.abs(w) < 0.5 || h <= 0) return '';
	const rr = Math.min(r, Math.abs(w), h / 2);
	const dir = w > 0 ? -1 : 1;
	return `M${x0},${y}H${x1 + dir * rr}Q${x1},${y} ${x1},${y + rr}V${y + h - rr}Q${x1},${y + h} ${x1 + dir * rr},${y + h}H${x0}Z`;
}
