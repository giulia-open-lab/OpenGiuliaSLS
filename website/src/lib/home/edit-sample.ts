/* The editable sample: two choices, four measured combinations. Changing a choice rewrites its line of the sample,
   moves the bars on fixed scales and updates the time each other button would give. */

interface Combo {
	cells: number;
	configure: number;
	simulation: number;
	gpuPeak: number; // GiB
	hostPeak: number; // GiB
}

const memory = (gib: number) => (gib < 1 ? `${Math.round(gib * 1024)} MiB` : `${gib.toFixed(2)} GiB`);

export function mountEditSample(root: HTMLElement) {
	const combos: Record<string, Combo> = JSON.parse(root.dataset.combos ?? '{}');
	const buttons = [...root.querySelectorAll<HTMLButtonElement>('[data-set]')];
	const reset = root.querySelector<HTMLButtonElement>('[data-reset]')!;
	const out = (name: string) => root.querySelector<HTMLElement>(`[data-out="${name}"]`)!;
	const bar = (name: string) => root.querySelector<HTMLElement>(`[data-bar="${name}"]`)!;
	const width = (el: HTMLElement, value: number) => {
		const max = Number(el.parentElement!.dataset.max);
		el.style.width = `${Math.max(0.6, (value / max) * 100)}%`;
	};
	const episode = (c: Combo) => `${(c.configure + c.simulation).toFixed(2)} s`;

	function render() {
		const scenario = root.dataset.scenario!;
		const preset = root.dataset.preset!;
		const c = combos[`${scenario}/${preset}`];
		for (const b of buttons) {
			const on = root.dataset[b.dataset.set!] === b.dataset.value;
			b.setAttribute('aria-pressed', String(on));
			if (on) root.querySelector<HTMLElement>(`[data-field="${b.dataset.set}"]`)!.textContent = `'${b.dataset.yaml}'`;
			// Each button previews the time it would give with the other choice kept
			const key = b.dataset.set === 'scenario' ? `${b.dataset.value}/${preset}` : `${scenario}/${b.dataset.value}`;
			b.querySelector('small')!.textContent = episode(combos[key]);
		}
		out('cells').textContent = String(c.cells);
		out('episode').textContent = episode(c);
		out('gpuPeak').textContent = memory(c.gpuPeak);
		out('hostPeak').textContent = memory(c.hostPeak);
		width(bar('configure'), c.configure);
		width(bar('simulation'), c.simulation);
		width(bar('gpuPeak'), c.gpuPeak);
		width(bar('hostPeak'), c.hostPeak);
		reset.disabled = scenario === 'uma' && preset === 'GiuliaStd';
	}

	for (const b of buttons) {
		b.addEventListener('click', () => {
			root.dataset[b.dataset.set!] = b.dataset.value!;
			render();
		});
	}
	reset.addEventListener('click', () => {
		root.dataset.scenario = 'uma';
		root.dataset.preset = 'GiuliaStd';
		render();
		root.querySelector<HTMLButtonElement>('[data-set="scenario"][data-value="uma"]')!.focus();
	});
	render();
}
