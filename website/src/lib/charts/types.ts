/* Chart specs: plain JSON, built at build time by the figure components and read by the engine. */

import type { TipRow } from './tooltip';

export type SeriesClass = 's1' | 's2' | 'base' | 'base-2' | 'ink';

export interface Margin {
	l: number;
	r: number;
	t: number;
	b: number;
}

export interface Series {
	key: string;
	label: string;
	cls: SeriesClass;
	hatch?: boolean;
	dashed?: boolean;
	byCategory?: boolean; // take the category's colour, e.g. one colour per preset
}

export interface Category {
	key: string;
	label: string; // "\n" splits it over two lines
	focus?: boolean;
	cls?: SeriesClass; // colours the marks of series marked byCategory (or all, when no series is)
}

/** One state of a chart: the selection the controls point at. */
export interface View {
	key: string;
	take?: string; // one-line takeaway; <b> allowed
}

export interface BarView extends View {
	values: (number | null)[][]; // [category][series]
	max: number; // fixed per view, so switching compares honestly
	min?: number;
	categories?: Category[]; // when the view ranks its own categories
	tips?: (TipRow[] | null)[]; // optional tooltip rows per category
	tipFoot?: string[];
	refs?: { value: number; label: string }[]; // reference lines, named and numbered
	valueTitle?: string; // overrides the spec's axis title, when views change unit
	unit?: string;
	digits?: number;
}

export interface BarSpec {
	kind: 'bar';
	orientation: 'vertical' | 'horizontal';
	width: number;
	height: number;
	margin: Margin;
	categories: Category[];
	series: Series[];
	stacked?: boolean;
	views: BarView[];
	valueTitle: string; // axis title, with unit
	unit: string; // after values in labels and tooltips
	digits: number;
	labels: 'all' | 'focus' | 'totals' | 'none';
	label: string; // accessible name of the chart
	ticks?: number;
}

export interface DotRow {
	key: string;
	label: string;
	/** Dumbbell: one value per series. Range: lo/q1/median/q3/hi. */
	values?: (number | null)[];
	range?: { q1: number; median: number; q3: number; cap: number; mean?: number };
	cls?: SeriesClass;
	note?: string;
}

export interface DotView extends View {
	rows: DotRow[];
	min: number;
	max: number;
}

export interface DotSpec {
	kind: 'dot';
	width: number;
	height: number;
	margin: Margin;
	scale: 'log' | 'linear';
	series: Series[];
	views: DotView[];
	valueTitle: string;
	unit: string;
	digits: number;
	label: string;
}

export interface LineSeries extends Series {
	values: number[];
	area?: boolean;
}

export interface LineSpec {
	kind: 'line';
	width: number;
	height: number;
	margin: Margin;
	x: number[];
	xTicks: number[];
	xFormat: 'hour' | 'number';
	yMax: number;
	yTicks: number[];
	yUnit: string;
	series: LineSeries[];
	extra?: { label: string; values: number[]; unit: string }[]; // shown in the tooltip only
	marks?: { x: number; label: string }[]; // vertical reference lines
	label: string;
	views: View[];
}

export interface ScatterPoint {
	key: string;
	label: string;
	x: number;
	y: number;
	cls: SeriesClass;
	focus?: boolean;
	dx?: number;
	dy?: number;
	anchor?: 'start' | 'middle' | 'end';
	tip?: TipRow[];
}

export interface ScatterView extends View {
	points: ScatterPoint[];
}

export interface ScatterSpec {
	kind: 'scatter';
	width: number;
	height: number;
	margin: Margin;
	xMin?: number; // 0 when absent
	xMax: number;
	yMin: number;
	yMax: number;
	xTitle: string;
	yTitle: string;
	xTicks: number[];
	yTicks: number[];
	digits: number;
	label: string;
	guides?: { c: number; label: string }[]; // lines y = x + c
	views: ScatterView[];
}

export type ChartSpec = BarSpec | DotSpec | LineSpec | ScatterSpec;

export interface Chart {
	setView(key: string): void;
}
