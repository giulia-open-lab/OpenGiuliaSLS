/* What the ComBO figures share: scenario names, configuration roles and labels, metric formats. */
import combo from '../../../data/combo.json';
import type { SeriesClass } from '../../../lib/charts/types';

export const SCENARIOS = combo.scenarios.map((s) => ({
	key: `${s.traffic}-${s.hour}`,
	label: `${s.traffic === 'low' ? 'Low' : 'Medium'} traffic, ${String(s.hour).padStart(2, '0')}:00`,
	rows: s.rows,
}));

/** ComBO and the global BO baseline get the two variant colours; the threshold policies stay grey. */
export function roleOf(config: string): SeriesClass {
	if (config === 'ComBO') return 's1';
	if (config === 'BO') return 's2';
	if (config.startsWith('H ')) return 'base';
	return 'base-2';
}

export const shortLabel = (config: string) => config.replace(' (', '\n(');

export const METRICS = [
	{ key: 'reward', label: 'Reward', digits: 2, max: 0.45, min: -0.05, unit: '' },
	{ key: 'active_cells', label: 'Active cells', digits: 0, max: 120, min: 0, unit: '' },
	{ key: 'power', label: 'Normalized power', digits: 2, max: 1, min: 0, unit: '' },
	{ key: 'sat_mean', label: 'Mean satisfaction', digits: 2, max: 1, min: 0, unit: '' },
	{ key: 'sat_p5', label: '5th-percentile satisfaction', digits: 2, max: 1, min: 0, unit: '' },
] as const;

export type Row = (typeof combo.scenarios)[number]['rows'][number];
