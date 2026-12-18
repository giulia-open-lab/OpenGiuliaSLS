/* Hovering or focusing a node highlights the edges that touch it and the nodes at their
   other end, and dims the rest: the relations of a block diagram, one node at a time. */

export function mountRelations(fig: HTMLElement) {
	const svg = fig.querySelector<SVGSVGElement>('svg.g-diagram-svg');
	if (!svg) return;
	const edges = [...svg.querySelectorAll<SVGPathElement>('path[data-edge]')];
	const clear = () => {
		fig.classList.remove('is-relating');
		for (const el of svg.querySelectorAll('.is-related')) el.classList.remove('is-related');
	};
	const relate = (id: string) => {
		clear();
		fig.classList.add('is-relating');
		svg.querySelector(`[data-node="${id}"]`)?.classList.add('is-related');
		for (const e of edges) {
			const [from, to] = e.dataset.edge!.split('>');
			if (from !== id && to !== id) continue;
			e.classList.add('is-related');
			svg.querySelector(`[data-node="${from === id ? to : from}"]`)?.classList.add('is-related');
		}
	};
	for (const node of svg.querySelectorAll<SVGGElement>('[data-node]')) {
		const id = node.dataset.node!;
		node.addEventListener('pointerenter', () => relate(id));
		node.addEventListener('focus', () => relate(id));
		node.addEventListener('pointerleave', clear);
		node.addEventListener('blur', clear);
	}
}
