/* A 4×8 panel and its beams. The surface is the array factor of a uniform planar array with
   half-wavelength spacing, steered to the selected beam: the narrow main lobe and its side
   lobes are computed, not drawn. The beam directions are an illustrative grid. */

import * as THREE from 'three';
import type { SceneContext, SceneHandle } from './base';

const ROWS = 4, COLS = 8;
const LENGTH = 3.4; // radius of the 0 dB gain, scene units
const FLOOR_DB = -30;

interface Beam {
	u: number; // sin(azimuth) cos(elevation)
	v: number; // sin(elevation)
}

/** A beam pointing at (azimuth, elevation), in degrees, expressed in the array's direction cosines. */
const toward = (azDeg: number, elDeg: number): Beam => {
	const az = (azDeg * Math.PI) / 180, el = (elDeg * Math.PI) / 180;
	return { u: Math.sin(az) * Math.cos(el), v: Math.sin(el) };
};
const AZIMUTHS = Array.from({ length: COLS }, (_, k) => -52.5 + 15 * k); // 8 directions, 15° apart
const BEAMS: Record<string, Beam[]> = {
	ssb: AZIMUTHS.map((az) => toward(az, -5)), // 8 beams sweeping azimuth
	csirs: [-20, -10, 0, 10].flatMap((el) => AZIMUTHS.map((az) => toward(az, el))), // 8 × 4 = 32 beams
};

/** Normalized array power |AF|² towards the direction (u, v) when steered to the beam. */
function arrayPower(u: number, v: number, beam: Beam) {
	let re = 0, im = 0;
	for (let m = 0; m < ROWS; m++)
		for (let n = 0; n < COLS; n++) {
			const phase = Math.PI * (n * (u - beam.u) + m * (v - beam.v)); // λ/2 spacing
			re += Math.cos(phase);
			im += Math.sin(phase);
		}
	return (re * re + im * im) / (ROWS * COLS) ** 2;
}

/** The gain surface over the front half-space, as a mesh with one vertex per (az, el) sample. */
function patternGeometry(beam: Beam) {
	const nAz = 90, nEl = 60;
	const pos: number[] = [], idx: number[] = [];
	for (let i = 0; i <= nEl; i++) {
		const el = -Math.PI / 2 + (Math.PI * i) / nEl;
		for (let j = 0; j <= nAz; j++) {
			const az = -Math.PI / 2 + (Math.PI * j) / nAz;
			const dir = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az));
			const p = arrayPower(dir.z, dir.y, beam);
			const db = Math.max(FLOOR_DB, 10 * Math.log10(Math.max(p, 1e-9)));
			const r = LENGTH * (1 - db / FLOOR_DB);
			pos.push(dir.x * r, dir.y * r, dir.z * r);
		}
	}
	for (let i = 0; i < nEl; i++)
		for (let j = 0; j < nAz; j++) {
			const a = i * (nAz + 1) + j, b = a + nAz + 1;
			idx.push(a, b, a + 1, b, b + 1, a + 1);
		}
	const g = new THREE.BufferGeometry();
	g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
	g.setIndex(idx);
	g.computeVertexNormals();
	return g;
}

const beamDir = (b: Beam) => {
	const el = Math.asin(b.v), az = Math.asin(b.u / Math.cos(el));
	return new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az));
};

export function build(ctx: SceneContext): SceneHandle {
	const { scene, camera, controls } = ctx;
	camera.position.set(6.4, 3.2, 5.6);
	controls.target.set(1.2, 0, 0);

	scene.add(new THREE.AmbientLight(0xffffff, 1.2));
	const key = new THREE.DirectionalLight(0xffffff, 1.6);
	key.position.set(5, 6, 4);
	scene.add(key);

	// The panel faces +x; elements every half wavelength (0.5 units)
	const plate = new THREE.Mesh(new THREE.BoxGeometry(0.06, ROWS * 0.5 + 0.3, COLS * 0.5 + 0.3), new THREE.MeshStandardMaterial({ roughness: 0.8 }));
	scene.add(plate);
	const elementMat = new THREE.MeshStandardMaterial({ roughness: 0.5 });
	for (let m = 0; m < ROWS; m++)
		for (let n = 0; n < COLS; n++) {
			const e = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.3, 0.3), elementMat);
			e.position.set(0.05, (m - (ROWS - 1) / 2) * 0.5, (n - (COLS - 1) / 2) * 0.5);
			scene.add(e);
		}

	const lobeMat = new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.62, roughness: 0.35, side: THREE.DoubleSide, depthWrite: false });
	const lobe = new THREE.Mesh(patternGeometry(BEAMS.csirs[0]), lobeMat);
	scene.add(lobe);
	const rayMat = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.55 });
	const selMat = new THREE.LineBasicMaterial();
	const rays = new THREE.Group();
	scene.add(rays);

	let set: 'ssb' | 'csirs' = 'csirs';
	let index = 0;
	const caption = ctx.label('', new THREE.Vector3(0, ROWS * 0.25 + 0.6, 0));
	ctx.label('4 × 8 panel, λ/2 spacing', new THREE.Vector3(0, -(ROWS * 0.25 + 0.55), 0));

	const draw = () => {
		const beams = BEAMS[set];
		rays.clear();
		beams.forEach((b, i) => {
			const end = beamDir(b).multiplyScalar(i === index ? LENGTH * 1.05 : LENGTH * 0.55);
			rays.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), end]), i === index ? selMat : rayMat));
		});
		lobe.geometry.dispose();
		lobe.geometry = patternGeometry(beams[index]);
		const d = beamDir(beams[index]);
		const az = Math.round((Math.atan2(d.z, d.x) * 180) / Math.PI), el = Math.round((Math.asin(d.y) * 180) / Math.PI);
		caption.textContent = `${set === 'ssb' ? 'SSB' : 'CSI-RS'} beam ${index + 1} of ${beams.length} · azimuth ${az}°, elevation ${el}°`;
		ctx.render();
	};
	const recolour = () => {
		plate.material.color.copy(ctx.color('raise'));
		elementMat.color.copy(ctx.color('base'));
		lobeMat.color.copy(ctx.color(set === 'ssb' ? 's1' : 's2'));
		rayMat.color.copy(ctx.color('ink-2'));
		selMat.color.copy(ctx.color('accent'));
	};
	recolour();
	ctx.onTheme(recolour);
	draw();

	// The sweep explains the codebook: beam after beam across directions, until the reader takes over
	let sweeping = !ctx.reduced, last = 0;
	const stop = () => (sweeping = false);
	ctx.root.querySelector('canvas')?.addEventListener('pointerdown', stop);
	ctx.animate((t) => {
		if (!sweeping) return false;
		if (t - last > 1500) {
			last = t;
			index = (index + 1) % BEAMS[set].length;
			draw();
		}
	});

	return {
		setOption(name, value) {
			stop();
			if (name === 'set') {
				set = value as 'ssb' | 'csirs';
				index = 0;
				recolour();
			} else if (name === 'beam') {
				const n = BEAMS[set].length;
				index = (index + (value === 'next' ? 1 : -1) + n) % n;
			}
			draw();
		},
	};
}
