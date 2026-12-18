/* The two-tier hexagonal deployment: 19 tri-sectorized sites 500 m apart, a 4G coverage
   layer and a 5G capacity layer on the same masts, and a HAPS above the whole area.
   One scene unit is 100 m on the ground; the HAPS altitude is not to scale. */

import * as THREE from 'three';
import type { SceneContext, SceneHandle } from './base';

const ISD = 5; // 500 m
const MAST = 0.25; // 25 m
const HAPS_Y = 9; // the platform flies at 20 km; drawn far lower to keep the scene readable

/** Axial coordinates of the 19 sites within two rings of the centre. */
const SITES: [number, number][] = [];
for (let q = -2; q <= 2; q++) for (let r = -2; r <= 2; r++) if (Math.abs(q + r) <= 2) SITES.push([q, r]);
const siteXZ = ([q, r]: [number, number]) => new THREE.Vector2(ISD * (q + r / 2), ISD * (Math.sqrt(3) / 2) * r);

/** A flat 120° wedge for one sector, pointing at `bearing` (radians), lifted to height y. */
function sectorWedge(radius: number, bearing: number, y: number) {
	const shape = new THREE.Shape();
	shape.moveTo(0, 0);
	shape.absarc(0, 0, radius, bearing - Math.PI / 3, bearing + Math.PI / 3, false);
	shape.lineTo(0, 0);
	const g = new THREE.ShapeGeometry(shape, 24);
	g.rotateX(-Math.PI / 2);
	g.translate(0, y, 0);
	return g;
}

export function build(ctx: SceneContext): SceneHandle {
	const { scene, camera, controls } = ctx;
	camera.position.set(19, 15, 23);
	controls.target.set(0, 2.2, 0);
	controls.autoRotate = !ctx.reduced;
	controls.autoRotateSpeed = 0.45;
	ctx.root.querySelector('canvas')?.addEventListener('pointerdown', () => (controls.autoRotate = false));
	if (controls.autoRotate) ctx.animate(() => controls.autoRotate);

	scene.add(new THREE.AmbientLight(0xffffff, 1.4));
	const sun = new THREE.DirectionalLight(0xffffff, 1.2);
	sun.position.set(10, 20, 6);
	scene.add(sun);

	const groundMat = new THREE.MeshStandardMaterial({ roughness: 1 });
	const ground = new THREE.Mesh(new THREE.CircleGeometry(ISD * 3.4, 72), groundMat);
	ground.rotation.x = -Math.PI / 2;
	scene.add(ground);

	const mastMat = new THREE.MeshStandardMaterial({ roughness: 0.6 });
	const mat4 = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.32, side: THREE.DoubleSide, depthWrite: false });
	const mat5 = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.38, side: THREE.DoubleSide, depthWrite: false });
	const layer4 = new THREE.Group(), layer5 = new THREE.Group();
	scene.add(layer4, layer5);
	const radius = ISD / Math.sqrt(3); // each sector reaches the hexagon edge
	// Sector bearings of the 3GPP layout: 30°, 150°, 270°
	const bearings = [30, 150, 270].map((d) => (d * Math.PI) / 180);
	for (const site of SITES) {
		const p = siteXZ(site);
		const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.09, MAST * 4, 8), mastMat);
		mast.position.set(p.x, MAST * 2, p.y);
		scene.add(mast);
		for (const b of bearings) {
			const w4 = new THREE.Mesh(sectorWedge(radius * 0.97, b, 0.03), mat4);
			w4.position.set(p.x, 0, p.y);
			layer4.add(w4);
			const w5 = new THREE.Mesh(sectorWedge(radius * 0.62, b, 0.09), mat5);
			w5.position.set(p.x, 0, p.y);
			layer5.add(w5);
		}
	}

	// The HAPS and its footprint over the whole area
	const hapsMat = new THREE.MeshStandardMaterial({ roughness: 0.4 });
	const haps = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), hapsMat);
	haps.scale.set(1.9, 0.62, 0.62);
	haps.position.set(0, HAPS_Y, 0);
	const footMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.1, side: THREE.DoubleSide, depthWrite: false });
	const cone = new THREE.Mesh(new THREE.ConeGeometry(ISD * 3.05, HAPS_Y, 72, 1, true), footMat);
	cone.position.set(0, HAPS_Y / 2, 0);
	const hapsGroup = new THREE.Group();
	hapsGroup.add(haps, cone);
	scene.add(hapsGroup);

	// Labels, and a scale bar between the centre site and its neighbour
	const a = siteXZ([0, 0]), b = siteXZ([1, 0]);
	const barMat = new THREE.LineBasicMaterial();
	scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(a.x, 0.2, a.y), new THREE.Vector3(b.x, 0.2, b.y)]), barMat));
	ctx.label('500 m between sites', new THREE.Vector3((a.x + b.x) / 2, 0.35, a.y));
	const hapsLabel = ctx.label('HAPS, 20 km up (not to scale)', new THREE.Vector3(0, HAPS_Y + 1.1, 0));
	ctx.label('19 sites × 3 sectors', new THREE.Vector3(0, 0.3, ISD * 2.6));

	const recolour = () => {
		groundMat.color.copy(ctx.color('surface'));
		mastMat.color.copy(ctx.color('ink-2'));
		mat4.color.copy(ctx.color('s1'));
		mat5.color.copy(ctx.color('s2'));
		hapsMat.color.copy(ctx.color('sky-object'));
		footMat.color.copy(ctx.color('sky-object'));
		barMat.color.copy(ctx.color('ink'));
	};
	recolour();
	ctx.onTheme(recolour);

	return {
		setOption(name, value) {
			if (name !== 'view') return;
			layer4.visible = value !== '5g';
			layer5.visible = value !== '4g';
			hapsGroup.visible = value === 'haps';
			hapsLabel.dataset.hidden = String(value !== 'haps');
		},
	};
}
