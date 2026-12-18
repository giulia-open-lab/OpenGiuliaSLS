/* Geometry for authoring block diagrams at build time: boxes and orthogonal edges. */

export interface Box {
	x: number;
	y: number;
	w: number;
	h: number;
}

export type Side = 'l' | 'r' | 't' | 'b';

/** The middle of one side of a box, optionally shifted along that side. */
export function anchor(b: Box, side: Side, shift = 0): [number, number] {
	if (side === 'l') return [b.x, b.y + b.h / 2 + shift];
	if (side === 'r') return [b.x + b.w, b.y + b.h / 2 + shift];
	if (side === 't') return [b.x + b.w / 2 + shift, b.y];
	return [b.x + b.w / 2 + shift, b.y + b.h];
}

/** A path through the points with rounded corners of radius r. */
export function rounded(points: [number, number][], r = 10): string {
	let d = `M${points[0][0]},${points[0][1]}`;
	for (let i = 1; i < points.length - 1; i++) {
		const [px, py] = points[i - 1], [x, y] = points[i], [nx, ny] = points[i + 1];
		const inLen = Math.hypot(x - px, y - py), outLen = Math.hypot(nx - x, ny - y);
		const k = Math.min(r, inLen / 2, outLen / 2);
		const ax = x - ((x - px) / inLen) * k, ay = y - ((y - py) / inLen) * k;
		const bx = x + ((nx - x) / outLen) * k, by = y + ((ny - y) / outLen) * k;
		d += `L${ax.toFixed(1)},${ay.toFixed(1)}Q${x},${y} ${bx.toFixed(1)},${by.toFixed(1)}`;
	}
	const [lx, ly] = points[points.length - 1];
	return d + `L${lx},${ly}`;
}

/** Waypoints from side `from` of a to side `to` of b: straight, one elbow or two. */
export function route(a: Box, b: Box, from: Side, to: Side, shiftA = 0, shiftB = 0): [number, number][] {
	const p = anchor(a, from, shiftA), q = anchor(b, to, shiftB);
	const horizontal = (s: Side) => s === 'l' || s === 'r';
	if (horizontal(from) && horizontal(to)) {
		if (Math.abs(p[1] - q[1]) < 0.5) return [p, q];
		const mx = (p[0] + q[0]) / 2;
		return [p, [mx, p[1]], [mx, q[1]], q];
	}
	if (!horizontal(from) && !horizontal(to)) {
		if (Math.abs(p[0] - q[0]) < 0.5) return [p, q];
		const my = (p[1] + q[1]) / 2;
		return [p, [p[0], my], [q[0], my], q];
	}
	return horizontal(from) ? [p, [q[0], p[1]], q] : [p, [p[0], q[1]], q];
}

/** A small arrowhead at the end of the last segment, pointing along it. */
export function arrowhead(points: [number, number][], size = 6): string {
	const [x1, y1] = points[points.length - 2], [x2, y2] = points[points.length - 1];
	const a = Math.atan2(y2 - y1, x2 - x1);
	const p = (ang: number) => `${(x2 - size * Math.cos(a + ang)).toFixed(1)},${(y2 - size * Math.sin(a + ang)).toFixed(1)}`;
	return `M${x2},${y2}L${p(0.45)}L${p(-0.45)}Z`;
}

/** An edge between two boxes: its path and its arrowhead. */
export function edge(a: Box, b: Box, from: Side = 'r', to: Side = 'l', opts: { shiftA?: number; shiftB?: number; r?: number } = {}) {
	const pts = route(a, b, from, to, opts.shiftA ?? 0, opts.shiftB ?? 0);
	return { d: rounded(pts, opts.r ?? 10), arrow: arrowhead(pts) };
}
