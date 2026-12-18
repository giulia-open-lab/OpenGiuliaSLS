/* Storyboard engine for the block diagrams, after the poster's schematic scene.
   A story is a list of beats {step, dur, cap, ev}; each event is [t (ms), type, ...args].
   State-changing events ('set', 'on', 'active') are folded into a snapshot per beat, so the
   step buttons can jump anywhere; transient ones ('move', 'check', 'hl') only animate. */

import { S, text, clamp, easeInOut, reducedMotion } from './svg';

export type Ev = [number, string, ...unknown[]];

export interface Beat {
	step: number;
	dur: number;
	cap: string;
	ev: Ev[];
}

export interface StoryState {
	load: Record<string, number>; // 0-100, drawn by node meters
	off: Record<string, boolean>;
	active: string[]; // nodes drawn as "current"
	note: Record<string, string>; // persistent short text next to a node
}

const clone = (s: StoryState): StoryState => ({ load: { ...s.load }, off: { ...s.off }, active: [...s.active], note: { ...s.note } });

function applyEvent(state: StoryState, ev: Ev) {
	const [, type, a, b] = ev;
	if (type === 'set') Object.assign(state.load, a as Record<string, number>);
	else if (type === 'on') for (const [id, on] of Object.entries(a as Record<string, boolean>)) state.off[id] = !on;
	else if (type === 'active') state.active = [...(a as string[])];
	else if (type === 'note') state.note[a as string] = b as string;
}

/** Draws a StoryState onto an SVG whose nodes carry data-node and whose edges carry data-edge. */
export class GraphHost {
	private readonly svg: SVGSVGElement;
	private readonly gFx: SVGGElement;
	private timers: number[] = [];

	constructor(svg: SVGSVGElement) {
		this.svg = svg;
		this.gFx = S('g', { class: 'fx' }, svg);
	}

	render(st: StoryState, instant: boolean) {
		if (instant) this.svg.closest('.g-diagram')?.classList.add('no-anim');
		for (const node of this.svg.querySelectorAll<SVGGElement>('[data-node]')) {
			const id = node.dataset.node!;
			node.classList.toggle('is-off', !!st.off[id]);
			node.classList.toggle('is-active', st.active.includes(id));
			const fill = node.querySelector<SVGRectElement>('.meter-fill');
			if (fill) {
				const load = st.load[id] ?? 0;
				fill.style.transform = `scaleX(${Math.max(0.001, load / 100)})`;
				fill.classList.toggle('is-hot', load > Number(node.dataset.hot ?? 101));
			}
			const note = node.querySelector<SVGTextElement>('.node-note');
			if (note) note.textContent = st.note[id] ?? '';
		}
		if (instant) {
			this.svg.getBoundingClientRect();
			requestAnimationFrame(() => requestAnimationFrame(() => this.svg.closest('.g-diagram')?.classList.remove('no-anim')));
		}
	}

	act(ev: Ev) {
		const [, type, a, b] = ev;
		if (type === 'move') this.pulse(a as string, (b as string) ?? 'fwd');
		else if (type === 'check') this.bubble(a as string, b as string);
		else if (type === 'hl') this.highlight(a as string[]);
	}

	clear() {
		this.timers.forEach(clearTimeout);
		this.timers = [];
		this.gFx.textContent = '';
		for (const n of this.svg.querySelectorAll('.is-hl')) n.classList.remove('is-hl');
	}

	/** A dot travelling along the edge path keyed `from>to` (data-edge). */
	private pulse(edgeKey: string, dir: string) {
		const path = this.svg.querySelector<SVGPathElement>(`path[data-edge="${edgeKey}"]`);
		if (!path) return;
		const L = path.getTotalLength();
		const dot = S('circle', { r: 5.5, class: 'pulse' }, this.gFx);
		const t0 = performance.now(), dur = 700;
		const step = (now: number) => {
			if (!dot.isConnected) return;
			const t = Math.min(1, (now - t0) / dur), e = easeInOut(t);
			const p = path.getPointAtLength(dir === 'back' ? (1 - e) * L : e * L);
			dot.setAttribute('cx', String(p.x));
			dot.setAttribute('cy', String(p.y));
			if (t < 1) requestAnimationFrame(step);
			else dot.remove();
		};
		requestAnimationFrame(step);
	}

	/** A bubble above a node with the rule and its numbers; ✗ marks a rule that fails. */
	private bubble(nodeId: string, content: string) {
		const node = this.svg.querySelector<SVGGElement>(`[data-node="${nodeId}"]`);
		if (!node) return;
		const box = node.getBBox();
		const g = S('g', { class: 'bubble ' + (content.includes('✗') ? 'no' : 'ok') }, this.gFx);
		const r = S('rect', { height: 28, rx: 8 }, g);
		const t = text(g, 0, 0, content, '', 'middle');
		const w = t.getComputedTextLength() + 22;
		const vb = this.svg.viewBox.baseVal;
		const cx = clamp(box.x + box.width / 2, w / 2 + 4, vb.width - w / 2 - 4);
		const cy = Math.max(18, box.y - 22);
		r.setAttribute('x', String(cx - w / 2));
		r.setAttribute('y', String(cy - 14));
		r.setAttribute('width', String(w));
		t.setAttribute('x', String(cx));
		t.setAttribute('y', String(cy + 4));
		this.timers.push(window.setTimeout(() => g.remove(), 2400));
	}

	private highlight(ids: string[]) {
		for (const id of ids) this.svg.querySelector(`[data-node="${id}"]`)?.classList.add('is-hl');
		this.timers.push(window.setTimeout(() => ids.forEach((id) => this.svg.querySelector(`[data-node="${id}"]`)?.classList.remove('is-hl')), 2400));
	}
}

/** Wire a story to its figure: snapshots, beats, step chips, play/pause, narration. */
export function mountStory(fig: HTMLElement, story: Beat[], initial: StoryState) {
	const svg = fig.querySelector<SVGSVGElement>('svg.g-diagram-svg')!;
	const host = new GraphHost(svg);
	const narr = fig.querySelector<HTMLElement>('.g-narr');
	const chips = [...fig.querySelectorAll<HTMLButtonElement>('.g-step')];
	const playBtn = fig.querySelector<HTMLButtonElement>('.g-play');
	const playIcon = playBtn?.querySelector('path');
	const reduce = reducedMotion();

	// Snapshot at the start of every beat, plus the final state
	const snaps: StoryState[] = [];
	const st = clone(initial);
	for (const beat of story) {
		snaps.push(clone(st));
		beat.ev.forEach((ev) => applyEvent(st, ev));
	}
	snaps.push(clone(st));

	let beat = 0, playing = !reduce, visible = false, started = false;
	let timers: number[] = [];
	const live = clone(initial);

	const clearAll = () => {
		timers.forEach(clearTimeout);
		timers = [];
		host.clear();
	};
	const setLive = (s: StoryState, instant: boolean) => {
		Object.assign(live, clone(s));
		host.render(live, instant);
	};
	const caption = (b: Beat) => {
		if (narr) narr.textContent = b.cap;
		chips.forEach((c) => c.setAttribute('aria-current', String(+c.dataset.step! === b.step)));
	};
	const runEvent = (ev: Ev) => {
		applyEvent(live, ev);
		host.render(live, false);
		host.act(ev);
	};
	const playBeat = (i: number, jump: boolean) => {
		clearAll();
		beat = i;
		const b = story[i];
		if (jump) setLive(snaps[i], true);
		caption(b);
		if (!playing) {
			setLive(snaps[i + 1], true);
			return;
		}
		b.ev.forEach((ev) => timers.push(window.setTimeout(() => runEvent(ev), ev[0])));
		timers.push(window.setTimeout(next, b.dur));
	};
	const next = () => {
		if (!visible) return; // resumes from here when the figure scrolls back into view
		if (beat + 1 < story.length) playBeat(beat + 1, false);
		else timers.push(window.setTimeout(() => playBeat(0, true), 600));
	};
	const setPlaying = (p: boolean) => {
		playing = p;
		playBtn?.setAttribute('aria-label', p ? 'Pause the animation' : 'Play the animation');
		playIcon?.setAttribute('d', p ? 'M2 1h3.5v12H2zm6.5 0H12v12H8.5z' : 'M3 1.5v11l9-5.5z');
		if (p) playBeat(beat, true);
		else {
			clearAll();
			setLive(snaps[beat + 1], true);
		}
	};

	playBtn?.addEventListener('click', () => setPlaying(!playing));
	chips.forEach((c) =>
		c.addEventListener('click', () => {
			const i = story.findIndex((b) => b.step === +c.dataset.step!);
			if (i >= 0) playBeat(i, true);
		}),
	);
	if (reduce && playBtn) playBtn.hidden = true;

	setLive(snaps[0], true);
	caption(story[0]);
	if (reduce) setLive(snaps[1], true);

	// Start when first seen, pause while off screen
	new IntersectionObserver((entries) => {
		const wasVisible = visible;
		visible = entries.some((e) => e.isIntersecting);
		if (visible && !started) {
			started = true;
			if (playing) playBeat(0, true);
		} else if (visible && !wasVisible && playing) {
			playBeat(beat, true);
		} else if (!visible) {
			clearAll();
		}
	}, { threshold: 0.35 }).observe(fig);
}
