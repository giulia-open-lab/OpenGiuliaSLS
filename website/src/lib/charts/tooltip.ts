/* The one tooltip every chart uses: a title, then one row per series with the value first. */

export interface TipRow {
	cls: string; // series class: its colour keys the row
	value: string;
	name: string;
	dashed?: boolean;
}

const SERIES_COLOR: Record<string, string> = {
	s1: 'var(--g-s1)',
	s2: 'var(--g-s2)',
	base: 'var(--g-base)',
	'base-2': 'var(--g-base-2)',
	ink: 'var(--g-ink)',
};

export function showTip(tip: HTMLElement, title: string, rows: TipRow[], foot = '') {
	tip.textContent = '';
	const th = document.createElement('div');
	th.className = 'th';
	th.textContent = title;
	tip.append(th);
	for (const row of rows) {
		const r = document.createElement('div');
		r.className = 'tr';
		const key = document.createElement('i');
		key.style.borderColor = SERIES_COLOR[row.cls] ?? 'var(--g-ink)';
		if (row.dashed) key.style.borderTopStyle = 'dashed';
		const value = document.createElement('b');
		value.textContent = row.value;
		const name = document.createElement('em');
		name.textContent = row.name;
		r.append(key, value, name);
		tip.append(r);
	}
	if (foot) {
		const f = document.createElement('div');
		f.className = 'tf';
		f.textContent = foot;
		tip.append(f);
	}
	tip.classList.add('on');
}

export function hideTip(tip: HTMLElement) {
	tip.classList.remove('on');
}

/**
 * Place the tooltip next to a point given in SVG units, flipping to the other side
 * near the right edge. The SVG scales with CSS, so units are converted to pixels.
 */
export function placeTip(tip: HTMLElement, svg: SVGSVGElement, x: number, y: number) {
	const box = svg.getBoundingClientRect();
	const vb = svg.viewBox.baseVal;
	const k = box.width / vb.width;
	const px = x * k, py = y * k;
	const w = tip.offsetWidth, h = tip.offsetHeight;
	let left = px + 14;
	if (left + w > box.width) left = px - 14 - w;
	tip.style.left = Math.max(0, left) + 'px';
	tip.style.top = Math.max(0, Math.min(box.height - h, py - h / 2)) + 'px';
}

/**
 * Arrow-key stepping over `count()` positions while the chart has focus, plus Escape.
 * `keys` names the two arrows that move backward and forward along the chart's axis.
 */
export function stepWithKeys(svg: SVGSVGElement, count: () => number, keys: [string, string], onStep: (i: number | null) => void) {
	let current: number | null = null;
	svg.addEventListener('keydown', (e) => {
		if (e.key === keys[0] || e.key === keys[1]) {
			const delta = e.key === keys[1] ? 1 : -1;
			const n = count();
			current = current === null ? (delta > 0 ? 0 : n - 1) : (current + delta + n) % n;
			onStep(current);
			e.preventDefault();
		} else if (e.key === 'Escape') {
			current = null;
			onStep(null);
		}
	});
	svg.addEventListener('blur', () => {
		current = null;
		onStep(null);
	});
	return {
		set(i: number | null) {
			current = i;
		},
	};
}
