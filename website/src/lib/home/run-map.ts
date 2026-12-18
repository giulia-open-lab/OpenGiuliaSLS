/* The opening's run map. Four steps rebuild the recorded episode (cells, UEs, best cell, throughput) when the sample
   opens or the replay button is pressed; pointing at a cell, or stepping with the arrow keys, reads that cell and
   lights the UEs it serves. Without script the SVG shows the last step. */
import { reducedMotion } from '../svg';
import { showTip, hideTip, placeTip, stepWithKeys } from '../charts/tooltip';

interface CellInfo {
	id: number;
	site: number;
	bearing: number;
	ues: number;
	tput: number;
	cx: string;
	cy: string;
}

const NARRATION = [
	'',
	'19 sites, 500 m apart, three cells each: the ITU-R M.2135 urban macro layout.',
	"570 UEs, placed uniformly at random with the episode's seed.",
	'Each UE joins the cell of its strongest SSB beam. Lines that leave the map reach a copy of the network across the edge: the layout wraps around.',
	"Each UE's throughput follows from the effective SINR of its CSI-RS beam.",
];
// How long each step holds before the next one starts, in ms
const HOLD = [0, 1100, 1500, 2600, 0];

export function mountRunMap(root: HTMLElement) {
	const svg = root.querySelector<SVGSVGElement>('svg[role="img"]')!;
	const tip = root.querySelector<HTMLElement>('.g-tip')!;
	const narr = root.querySelector<HTMLElement>('.g-narr')!;
	const stepButtons = [...root.querySelectorAll<HTMLButtonElement>('.g-step')];
	const replay = root.querySelector<HTMLButtonElement>('.g-play')!;
	const cells: CellInfo[] = JSON.parse(root.dataset.cells ?? '[]');
	const polys = [...svg.querySelectorAll<SVGPolygonElement>('.cell')];
	const uesByCell = new Map<number, SVGCircleElement[]>();
	for (const ue of svg.querySelectorAll<SVGCircleElement>('.ue')) {
		const id = Number(ue.dataset.cell);
		if (!uesByCell.has(id)) uesByCell.set(id, []);
		uesByCell.get(id)!.push(ue);
	}

	let timer = 0;
	let stage = 4;

	function show(n: number) {
		stage = n;
		root.dataset.stage = String(n);
		for (const b of stepButtons) b.setAttribute('aria-current', String(Number(b.dataset.step) === n));
		narr.textContent = NARRATION[n];
	}

	/** Jump to a step without transitions: used to go back, and to clear the map before a replay. */
	function jump(n: number) {
		root.classList.add('is-resetting');
		show(n);
		void svg.getBoundingClientRect(); // apply the jump before transitions come back
		root.classList.remove('is-resetting');
	}

	function advance(n: number) {
		show(n);
		if (n < 4) timer = window.setTimeout(() => advance(n + 1), HOLD[n]);
	}

	function play() {
		clearTimeout(timer);
		if (reducedMotion()) {
			jump(4);
			return;
		}
		jump(0);
		requestAnimationFrame(() => advance(1));
	}

	for (const b of stepButtons) {
		b.addEventListener('click', () => {
			clearTimeout(timer);
			const n = Number(b.dataset.step);
			if (n < stage || reducedMotion()) jump(n);
			else show(n);
		});
	}
	replay.addEventListener('click', play);
	root.addEventListener('g:play', play);

	// One cell at a time: its hexagon, the UEs it serves and a tooltip with its numbers
	let lit: number | null = null;
	function light(i: number | null) {
		if (lit !== null) {
			polys[lit].classList.remove('on');
			for (const ue of uesByCell.get(cells[lit].id) ?? []) ue.classList.remove('on');
		}
		lit = i;
		root.classList.toggle('is-focus', i !== null);
		if (i === null) {
			hideTip(tip);
			return;
		}
		const c = cells[i];
		polys[i].classList.add('on');
		for (const ue of uesByCell.get(c.id) ?? []) ue.classList.add('on');
		showTip(tip, `Cell ${c.id}, site ${c.site}`, [
			{ cls: 'ink', value: String(c.ues), name: c.ues === 1 ? 'UE served' : 'UEs served' },
			{ cls: 'ink', value: `${c.tput.toFixed(1)} Mbps`, name: 'cell throughput' },
		], `Antenna facing ${c.bearing < 0 ? c.bearing + 360 : c.bearing}°`);
		placeTip(tip, svg, Number(c.cx), Number(c.cy));
	}
	polys.forEach((p, i) => {
		p.addEventListener('pointerenter', () => light(i));
	});
	svg.addEventListener('pointerleave', () => light(null));
	svg.addEventListener('blur', () => light(null));
	stepWithKeys(svg, () => cells.length, ['ArrowLeft', 'ArrowRight'], light);
}
