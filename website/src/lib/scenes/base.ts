/* What every 3D scene shares: renderer, camera, orbit controls, theme colours, on-demand
   rendering, HTML labels that follow 3D points, and a reset of the view. */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export interface SceneContext {
	root: HTMLElement;
	scene: THREE.Scene;
	camera: THREE.PerspectiveCamera;
	controls: OrbitControls;
	reduced: boolean;
	/** The colour of a theme token, --g-<name>, as currently resolved. */
	color(name: string): THREE.Color;
	/** Called on every theme switch, to recolour materials. */
	onTheme(fn: () => void): void;
	/** Called each frame while the scene animates; return false to stop. */
	animate(fn: (t: number) => boolean | void): void;
	render(): void;
	/** An HTML label pinned to a 3D point. */
	label(text: string, at: THREE.Vector3): HTMLSpanElement;
}

export interface SceneHandle {
	setOption?(name: string, value: string): void;
}

export function startScene(root: HTMLElement, build: (ctx: SceneContext) => SceneHandle) {
	const box = root.querySelector<HTMLElement>('.g-scene-canvas')!;
	const labelsLayer = root.querySelector<HTMLElement>('.g-scene-labels')!;
	const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

	const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
	renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
	box.prepend(renderer.domElement);
	renderer.domElement.setAttribute('tabindex', '0');
	renderer.domElement.setAttribute('aria-label', root.dataset.label ?? '3D scene');

	const scene = new THREE.Scene();
	const camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.1, 5000);
	const controls = new OrbitControls(camera, renderer.domElement);
	controls.enableDamping = !reduced;
	controls.dampingFactor = 0.08;
	controls.listenToKeyEvents(renderer.domElement);

	const styles = () => getComputedStyle(document.documentElement);
	const themeFns: (() => void)[] = [];
	const ticks: ((t: number) => boolean | void)[] = [];
	const labels: { el: HTMLSpanElement; at: THREE.Vector3 }[] = [];
	let frame = 0;

	const ctx: SceneContext = {
		root,
		scene,
		camera,
		controls,
		reduced,
		color: (name) => new THREE.Color(styles().getPropertyValue(`--g-${name}`).trim() || '#888'),
		onTheme: (fn) => themeFns.push(fn),
		animate: (fn) => {
			ticks.push(fn);
			request();
		},
		render: () => request(),
		label: (text, at) => {
			const el = document.createElement('span');
			el.textContent = text;
			labelsLayer.append(el);
			labels.push({ el, at });
			return el;
		},
	};

	const placeLabels = () => {
		const w = box.clientWidth, h = box.clientHeight;
		for (const { el, at } of labels) {
			const p = at.clone().project(camera);
			const hidden = p.z > 1 || el.dataset.hidden === 'true';
			el.style.display = hidden ? 'none' : '';
			el.style.left = `${((p.x + 1) / 2) * w}px`;
			el.style.top = `${((1 - p.y) / 2) * h}px`;
		}
	};
	const draw = (now: number) => {
		frame = 0;
		const keep = controls.update() as unknown as boolean;
		let animating = false;
		for (let i = ticks.length - 1; i >= 0; i--) {
			if (ticks[i](now) === false) ticks.splice(i, 1);
			else animating = true;
		}
		renderer.render(scene, camera);
		placeLabels();
		if (animating || keep) request();
	};
	function request() {
		if (!frame) frame = requestAnimationFrame(draw);
	}
	controls.addEventListener('change', request);

	const resize = () => {
		const w = box.clientWidth, h = box.clientHeight;
		renderer.setSize(w, h, false);
		camera.aspect = w / h;
		camera.updateProjectionMatrix();
		request();
	};
	new ResizeObserver(resize).observe(box);

	const handle = build(ctx);
	const home = { pos: camera.position.clone(), target: controls.target.clone() };
	resize();

	root.querySelector('.g-scene-reset')?.addEventListener('click', () => {
		camera.position.copy(home.pos);
		controls.target.copy(home.target);
		controls.update();
		request();
	});
	for (const b of root.querySelectorAll<HTMLButtonElement>('button[data-option]')) {
		b.addEventListener('click', () => {
			const name = b.dataset.option!;
			for (const other of root.querySelectorAll<HTMLButtonElement>(`button[data-option="${name}"]`)) other.setAttribute('aria-pressed', String(other === b));
			handle.setOption?.(name, b.dataset.value!);
			request();
		});
	}
	new MutationObserver(() => {
		themeFns.forEach((fn) => fn());
		request();
	}).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

	root.classList.add('is-3d');
	request();
}
