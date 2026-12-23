/* Mount every chart figure on the page: read its JSON spec, draw it, wire its controls.
   Controls are buttons with data-control (the dimension) and data-value; the view key
   joins the selected values in the order the figure declares in data-view-order. */

import { BarChart } from './bar';
import { DotChart } from './dot';
import { LineChart } from './line';
import { ScatterChart } from './scatter';
import type { Chart, ChartSpec } from './types';

function create(plot: HTMLElement, spec: ChartSpec): Chart {
	switch (spec.kind) {
		case 'bar':
			return new BarChart(plot, spec);
		case 'dot':
			return new DotChart(plot, spec);
		case 'line':
			return new LineChart(plot, spec);
		case 'scatter':
			return new ScatterChart(plot, spec);
	}
}

function wireControls(fig: HTMLElement, chart: Chart) {
	const order = (fig.dataset.viewOrder ?? '').split(',').filter(Boolean);
	if (order.length === 0) return;
	const state: Record<string, string> = {};
	const buttons = [...fig.querySelectorAll<HTMLButtonElement>('button[data-control]')];
	for (const b of buttons) if (b.getAttribute('aria-pressed') === 'true') state[b.dataset.control!] = b.dataset.value!;
	for (const b of buttons) {
		b.addEventListener('click', () => {
			const dim = b.dataset.control!;
			state[dim] = b.dataset.value!;
			for (const other of buttons) if (other.dataset.control === dim) other.setAttribute('aria-pressed', String(other === b));
			chart.setView(order.map((d) => state[d]).join('|'));
		});
	}
}

export function mountCharts() {
	for (const fig of document.querySelectorAll<HTMLElement>('[data-g-chart]:not([data-mounted])')) {
		fig.dataset.mounted = '';
		const plot = fig.querySelector<HTMLElement>('.g-plot')!;
		const spec = JSON.parse(fig.querySelector('script[type="application/json"]')!.textContent!) as ChartSpec;
		const chart = create(plot, spec);
		plot.classList.remove('is-pending');
		if (plot.dataset.scroll === 'end') plot.scrollLeft = plot.scrollWidth; // only moves where the plot scrolls
		wireControls(fig, chart);
	}
}
