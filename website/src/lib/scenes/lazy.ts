/* Mount a 3D scene when its figure comes near the viewport, if WebGL is available; otherwise the 2D figure stays.
   three.js and the scene module are fetched only then: this module imports neither. */
import type { SceneContext, SceneHandle } from './base';

export function lazyScene(root: HTMLElement, load: () => Promise<(ctx: SceneContext) => SceneHandle>) {
	const probe = document.createElement('canvas');
	const gl = probe.getContext('webgl2') ?? probe.getContext('webgl');
	if (!gl) return;
	gl.getExtension('WEBGL_lose_context')?.loseContext(); // the probe's context is not needed any more
	const io = new IntersectionObserver(
		async (entries) => {
			if (!entries.some((e) => e.isIntersecting)) return;
			io.disconnect();
			const [{ startScene }, build] = await Promise.all([import('./base'), load()]);
			startScene(root, build);
		},
		{ rootMargin: '300px' },
	);
	io.observe(root);
}
