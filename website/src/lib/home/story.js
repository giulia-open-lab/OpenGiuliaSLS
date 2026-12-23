/* The home page's figures, drawn from the site's data (script#gdata, built by src/pages/index.astro from
   src/data/home-run.json, performance.json and combo.json): the block diagrams and their arrows, the map of
   the recorded run, the channel families, the event timeline, the shutdown cycle and the two charts.
   Plain DOM and SVG, no library; every text that comes from the data is set with textContent. */
{
	const calm = matchMedia('(prefers-reduced-motion:reduce)');
	const NS = 'http://www.w3.org/2000/svg';
	const $ = (id) => document.getElementById(id);
	const S = (tag, attrs, parent) => {
		const n = document.createElementNS(NS, tag);
		if (attrs) for (const k in attrs) n.setAttribute(k, attrs[k]);
		if (parent) parent.appendChild(n);
		return n;
	};
	const H = (tag, cls, text, parent) => {
		const n = document.createElement(tag);
		if (cls) n.className = cls;
		if (text != null) n.textContent = text;
		if (parent) parent.appendChild(n);
		return n;
	};
	let G = null;
	try {
		G = JSON.parse($('gdata').textContent);
	} catch (e) {}
	const tip = $('tip');
	const tipAt = (build, x, y) => {
		tip.textContent = '';
		build(tip);
		tip.hidden = false;
		const w = tip.offsetWidth,
			h = tip.offsetHeight;
		let tx = x + 16,
			ty = y + 14;
		if (tx + w > innerWidth - 8) tx = Math.max(8, x - w - 16);
		if (ty + h > innerHeight - 8) ty = Math.max(8, y - h - 14);
		tip.style.left = tx + 'px';
		tip.style.top = ty + 'px';
	};
	const tipOff = () => {
		tip.hidden = true;
	};
	const segment = (host, items, onPick, start) => {
		const bs = items.map((it, k) => {
			const b = H('button', null, null, host);
			b.type = 'button';
			if (it.n != null) H('b', null, String(it.n), b);
			b.append(it.t);
			b.setAttribute('aria-pressed', k === start ? 'true' : 'false');
			b.addEventListener('click', () => {
				pick(k);
				onPick(k, true);
			});
			return b;
		});
		const pick = (k) => bs.forEach((b, j) => b.setAttribute('aria-pressed', j === k ? 'true' : 'false'));
		return pick;
	};
	const charts = [];
	const player = (btn, n, go, ms) => {
		let t = null;
		const stop = () => {
			clearInterval(t);
			t = null;
		};
		btn.addEventListener('click', () => {
			stop();
			let k = 0;
			go(k);
			t = setInterval(() => {
				k++;
				if (k >= n) {
					stop();
					return;
				}
				go(k);
			}, ms);
		});
		return stop;
	};

	/* ---------- block diagrams ---------- */
	document.querySelectorAll('.dia').forEach((d) => [...d.children].forEach((n, i) => n.style.setProperty('--i', i)));
	const box = (el) => {
		const l = el.offsetLeft,
			t = el.offsetTop,
			w = el.offsetWidth,
			h = el.offsetHeight;
		return { l: l, t: t, r: l + w, b: t + h, x: l + w / 2, y: t + h / 2, w: w, h: h };
	};
	const drawIn = (paths, delay) => {
		if (calm.matches) return;
		paths.forEach((p, i) => {
			if (!p.animate) return;
			const L = p.getTotalLength(),
				mk = p.getAttribute('marker-end');
			if (mk) p.removeAttribute('marker-end');
			const dash = p.style.strokeDasharray;
			p.style.strokeDasharray = L + ' ' + L;
			const an = p.animate([{ strokeDashoffset: L }, { strokeDashoffset: 0 }], {
				duration: 900,
				delay: delay + i * 70,
				easing: 'cubic-bezier(.3,.7,.2,1)',
				fill: 'backwards',
			});
			an.onfinish = () => {
				p.style.strokeDasharray = dash;
				if (mk) p.setAttribute('marker-end', mk);
			};
		});
	};
	const diagrams = [...document.querySelectorAll('.dia')].map((dia, n) => {
		const spec = JSON.parse(dia.querySelector('script.edges').textContent);
		const svg = document.createElementNS(NS, 'svg');
		svg.setAttribute('class', 'edges');
		svg.setAttribute('aria-hidden', 'true');
		dia.prepend(svg);
		const id = 'd' + n;
		const defs =
			'<defs>' +
			['', 'ds', 'rd']
				.map(
					(s) =>
						'<marker id="' +
						id +
						'm' +
						s +
						'" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="mk' +
						(s ? '-' + s : '') +
						'" d="M0,1L9,5L0,9z"/></marker>',
				)
				.join('') +
			'</defs>';
		let first = true;
		return () => {
			svg.setAttribute('viewBox', '0 0 ' + dia.clientWidth + ' ' + dia.clientHeight);
			let out = '';
			spec.forEach((e) => {
				const fa = $(e.f),
					fb = $(e.t);
				if (!fa || !fb) return;
				const a = box(fa),
					b = box(fb),
					st = e.s || '';
				let d,
					lx,
					ly,
					an = 'middle';
				if (e.r === 'mid') {
					const ym = (a.b + b.t) / 2;
					d =
						'M' +
						a.x +
						',' +
						a.b +
						' V' +
						(ym - 10) +
						' Q' +
						a.x +
						',' +
						ym +
						' ' +
						(a.x + (b.x < a.x ? -10 : 10)) +
						',' +
						ym +
						' H' +
						(b.x + (b.x < a.x ? 10 : -10)) +
						' Q' +
						b.x +
						',' +
						ym +
						' ' +
						b.x +
						',' +
						(ym + 10) +
						' V' +
						(b.t - 4);
					lx = (a.x + b.x) / 2;
					ly = ym - 9;
				} else if (e.r === 'under') {
					const y = Math.max(a.b, b.b) + 26;
					d =
						'M' +
						a.x +
						',' +
						a.b +
						' V' +
						(y - 10) +
						' Q' +
						a.x +
						',' +
						y +
						' ' +
						(a.x + (b.x < a.x ? -10 : 10)) +
						',' +
						y +
						' H' +
						(b.x + (b.x < a.x ? 10 : -10)) +
						' Q' +
						b.x +
						',' +
						y +
						' ' +
						b.x +
						',' +
						(y - 10) +
						' V' +
						(b.b + 4);
					lx = (a.x + b.x) / 2;
					ly = y + 17;
				} else if (Math.abs(a.y - b.y) < Math.min(a.h, b.h) / 2) {
					const rt = b.x > a.x,
						x1 = rt ? a.r : a.l,
						x2 = rt ? b.l - 4 : b.r + 4,
						y = (Math.max(a.t, b.t) + Math.min(a.b, b.b)) / 2;
					d = 'M' + x1 + ',' + y + ' H' + x2;
					lx = (x1 + x2) / 2;
					ly = y - 8;
				} else if (Math.abs(a.x - b.x) < Math.min(a.w, b.w) / 2) {
					const dn = b.y > a.y,
						y1 = dn ? a.b : a.t,
						y2 = dn ? b.t - 4 : b.b + 4,
						x = a.x;
					d = 'M' + x + ',' + y1 + ' V' + y2;
					lx = x + 9;
					ly = (y1 + y2) / 2 + 4;
					an = 'start';
				} else {
					const rt = b.x > a.x,
						x1 = rt ? a.r : a.l,
						x2 = rt ? b.l - 4 : b.r + 4,
						m = (x2 - x1) / 2,
						y1 = a.y + (e.ay || 0),
						y2 = b.y + (e.by || 0);
					d = 'M' + x1 + ',' + y1 + ' C' + (x1 + m) + ',' + y1 + ' ' + (x2 - m) + ',' + y2 + ' ' + x2 + ',' + y2;
					lx = (x1 + x2) / 2;
					ly = (y1 + y2) / 2 - 8;
				}
				out += '<path class="' + st + '" d="' + d + '" marker-end="url(#' + id + 'm' + st + ')"/>';
				if (e.l) out += '<text x="' + lx + '" y="' + ly + '" text-anchor="' + an + '">' + e.l + '</text>';
			});
			svg.innerHTML = defs + out;
			if (first)
				drawIn(
					[...svg.children].filter((p) => p.tagName === 'path'),
					350,
				);
			first = false;
		};
	});

	/* ---------- the run map ---------- */
	const run = G && G.run;
	const rmSec = $('run'),
		rmap = $('rmap');
	const RM_TXT = [
		'Cells: {S} sites {I} m apart, three cells each, in the ITU-R M.2135 urban macro layout.',
		'UEs: {N}, placed uniformly at random with the episode’s seed.',
		'Serving cell: each UE joins the cell of its strongest SSB beam. The layout wraps around, so {W} UEs near the edge join a cell across the opposite edge.',
		'Throughput: from the effective SINR of each UE’s CSI-RS beam. Mean {M} Mbps, 5th percentile {P} Mbps, median {D} Mbps, highest {X} Mbps.',
	];
	let rmStep = null;
	if (run) {
		const R = run.isd / 3,
			rad = (d) => (d * Math.PI) / 180,
			f2 = (v) => v.toFixed(2);
		const wrapped = run.ues.filter((u) => u[3] > 0).length,
			st = run.stats;
		const txt = RM_TXT.map((s) =>
			s
				.replace('{S}', st.n_site)
				.replace('{I}', String(run.isd))
				.replace('{N}', st.n_ue)
				.replace('{W}', wrapped)
				.replace('{M}', f2(st.mean_Mbps))
				.replace('{P}', f2(st.p5_Mbps))
				.replace('{D}', f2(st.median_Mbps))
				.replace('{X}', f2(st.max_Mbps)),
		);
		txt.forEach((t) => H('li', null, t, $('rm-words')));
		const hexes = run.cells.map((c) => {
			const cx = c.x + R * Math.cos(rad(c.bearing)),
				cy = c.y + R * Math.sin(rad(c.bearing));
			return Array.from({ length: 6 }, (_, k) => [
				cx + R * Math.cos(rad(c.bearing + 180 + 60 * k)),
				cy + R * Math.sin(rad(c.bearing + 180 + 60 * k)),
			]);
		});
		const pts = hexes.flat().concat(run.ues.map((u) => [u[0], u[1]])),
			pad = 30;
		const xmin = Math.min(...pts.map((p) => p[0])) - pad,
			xmax = Math.max(...pts.map((p) => p[0])) + pad,
			ymin = Math.min(...pts.map((p) => p[1])) - pad,
			ymax = Math.max(...pts.map((p) => p[1])) + pad;
		const X = (x) => (x - xmin).toFixed(1),
			Y = (y) => (ymax - y).toFixed(1);
		rmap.setAttribute('viewBox', '0 0 ' + Math.round(xmax - xmin) + ' ' + Math.round(ymax - ymin));
		rmap.setAttribute(
			'aria-label',
			'Map of the episode: 57 hexagonal cells on 19 sites and 570 UEs shaded by throughput, mean ' +
				f2(st.mean_Mbps) +
				' Mbps. Use the arrow keys to read the cells one by one.',
		);
		const bins = [
			[0, 2, 'under 2'],
			[2, 5, '2 to 5'],
			[5, 10, '5 to 10'],
			[10, 20, '10 to 20'],
			[20, 1e9, '20 or more'],
		];
		const binOf = (t) => bins.findIndex((b) => t >= b[0] && t < b[1]);
		const gC = S('g', null, rmap),
			gL = S('g', { 'aria-hidden': 'true' }, rmap),
			gU = S('g', { 'aria-hidden': 'true' }, rmap),
			gS = S('g', { 'aria-hidden': 'true' }, rmap);
		const site = new Map(run.cells.map((c) => [c.id, c]));
		const delay = (i) => Math.round(((i * 0.6180339887) % 1) * 700);
		const polys = hexes.map((h, i) =>
			S('polygon', { class: 'cell', points: h.map((p) => X(p[0]) + ',' + Y(p[1])).join(' ') }, gC),
		);
		const byCell = new Map();
		run.ues.forEach((u, i) => {
			const c = site.get(u[2]),
				sh = run.shifts[u[3]];
			const l = S(
				'line',
				{
					class: 'link' + (u[3] > 0 ? ' wrapped' : ''),
					x1: X(u[0]),
					y1: Y(u[1]),
					x2: X(c.x + sh[0]),
					y2: Y(c.y + sh[1]),
					pathLength: 1,
				},
				gL,
			);
			l.style.setProperty('--d', delay(i) + 'ms');
			const k = S('circle', { class: 'ue b' + binOf(u[4]), cx: X(u[0]), cy: Y(u[1]), r: 12 }, gU);
			k.style.setProperty('--d', delay(i) + 'ms');
			if (!byCell.has(u[2])) byCell.set(u[2], []);
			byCell.get(u[2]).push(l, k);
		});
		[...new Map(run.cells.map((c) => [c.site, c])).values()].forEach((c) =>
			S('circle', { class: 'site', cx: X(c.x), cy: Y(c.y), r: 17 }, gS),
		);
		const counts = bins.map((_, i) => run.ues.filter((u) => binOf(u[4]) === i).length);
		bins.forEach((b, i) => {
			const li = H('li', null, null, $('rm-key'));
			const sw = H('i', null, null, li);
			sw.style.background = 'var(--b' + i + ')';
			li.append(b[2]);
			H('em', null, counts[i] + ' UEs', li);
		});
		[
			['Mean', st.mean_Mbps],
			['5th percentile', st.p5_Mbps],
			['Median', st.median_Mbps],
		].forEach(([t, v]) => {
			const d = H('div', null, null, $('rm-stats'));
			H('dt', null, t, d);
			const dd = H('dd', null, f2(v), d);
			H('small', null, 'Mbps', dd);
		});
		let cur = -1;
		const sel = (i, x, y) => {
			polys.forEach((p) => p.classList.remove('sel'));
			rmSec.querySelectorAll('.ue.sel,.link.sel').forEach((n) => n.classList.remove('sel'));
			if (i < 0) {
				rmSec.classList.remove('focus');
				tipOff();
				return;
			}
			const c = run.cells[i];
			polys[i].classList.add('sel');
			(byCell.get(c.id) || []).forEach((n) => n.classList.add('sel'));
			rmSec.classList.add('focus');
			tipAt(
				(t) => {
					H('b', null, 'Cell ' + c.id + ' · site ' + c.site, t);
					H('div', null, c.ues + ' UEs · ' + f2(c.tput) + ' Mbps in total', t);
					H('div', null, 'bearing ' + c.bearing + '°', t).style.color = 'var(--sl)';
				},
				x,
				y,
			);
		};
		polys.forEach((p, i) => {
			p.addEventListener('pointermove', (e) => sel(i, e.clientX, e.clientY));
			p.addEventListener('pointerleave', () => sel(-1));
		});
		rmap.addEventListener('keydown', (e) => {
			if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
				cur = (cur + 1) % polys.length;
			} else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
				cur = (cur - 1 + polys.length) % polys.length;
			} else if (e.key === 'Escape') {
				cur = -1;
				sel(-1);
				return;
			} else return;
			e.preventDefault();
			const r = polys[cur].getBoundingClientRect();
			sel(cur, r.left + r.width / 2, r.top + r.height / 2);
		});
		rmap.addEventListener('blur', () => {
			cur = -1;
			sel(-1);
		});
		const pick = segment(
			$('rm-steps'),
			['Cells', 'UEs', 'Serving cell', 'Throughput'].map((t, k) => ({ n: k + 1, t: t })),
			(k) => show(k),
			3,
		);
		const show = (k) => {
			rmSec.dataset.step = String(k + 1);
			pick(k);
			$('rm-narr').textContent = txt[k];
		};
		rmStep = show;
		player($('rm-play'), 4, show, 1700);
		$('rm-narr').textContent = txt[3];
		if ('IntersectionObserver' in window && !calm.matches) {
			rmSec.dataset.step = '1';
			$('rm-narr').textContent = txt[0];
			pick(0);
			const io = new IntersectionObserver(
				(es) => {
					if (es[0].isIntersecting) {
						io.disconnect();
						let k = 0;
						const t = setInterval(() => {
							k++;
							show(k);
							if (k >= 3) clearInterval(t);
						}, 1300);
					}
				},
				{ threshold: 0.35 },
			);
			io.observe(rmap);
		}
	}

	/* ---------- channel families ---------- */
	const FAM = [
		[
			'TR 38.901',
			'3GPP TR 38.901 · 5G UMa and UMi',
			{ los: 'TR 38.901', k: 'log-normal', pl: 'breakpoint d_BP', o2i: 'low/high loss' },
		],
		[
			'M.2135',
			'ITU-R M.2135 · IMT-Advanced UMa and UMi',
			{ los: 'M.2135', k: 'M.2135', pl: 'M.2135', o2i: 'in path loss' },
		],
		['TR 36.814', '3GPP TR 36.814 · LTE Case 1', { los: 'Case 1', k: 'TR 36.814', pl: 'Case 1', o2i: '' }],
		['TR 36.777', '3GPP TR 36.777 · aerial UEs', { los: 'height-aware', k: 'Annex B', pl: 'up to 300 m', o2i: '' }],
		[
			'TR 38.811',
			'3GPP TR 38.811 · non-terrestrial and HAPS',
			{ los: 'elevation', k: 'elevation bins', pl: '+ atmosphere', o2i: 'elevation' },
		],
	];
	const famShow = (k, flash) => {
		const f = FAM[k];
		$('fam-name').textContent =
			f[1] + ': only the large-scale models change.';
		Object.entries(f[2]).forEach(([id, t]) => {
			const b = $('c-' + id);
			b.querySelector('.note').textContent = t || 'not modelled';
			b.classList.toggle('new', !!t);
			b.classList.toggle('off', !t);
			if (flash && !calm.matches) {
				b.classList.remove('flash');
				void b.offsetWidth;
				b.classList.add('flash');
			}
		});
	};
	segment(
		$('fam'),
		FAM.map((f) => ({ t: f[0] })),
		(k) => famShow(k, true),
		0,
	);
	famShow(0, false);

	/* ---------- event timeline ---------- */
	// An example of event_scheduling_info with three cadences: shadowing every 5 s, cell selection every 2 s and
	// the fast chain every second. A capacity cell also leaves the queue at t = 2 s and is woken at t = 4 s.
	const T = ['t = 0', 't = 1 s', 't = 2 s', 't = 3 s', 't = 4 s', 't = 5 s'];
	const RUN = (s) => ['run', '', s === 1 ? 'returns 10⁶ µs → again in 1 s' : 'returns ' + s + '·10⁶ µs → again in ' + s + ' s'];
	const LANES = [
		{ name: 'UE deployment', when: 'once per episode', at: [0], chip: ['place', 'k1', 'configure() places the UEs'] },
		{ name: 'Shadowing', when: 'every 5 s', every: 5, chip: RUN(5) },
		{ name: 'Cell selection', when: 'every 2 s', every: 2, chip: RUN(2) },
		{ name: 'Fast fading, SINR, rate', when: 'every second', every: 1, chip: RUN(1) },
		{
			name: 'Carrier shutdown',
			when: 'one capacity cell',
			every: 1,
			chip: RUN(1),
			special: {
				2: ['−1 · out', 'out', 'returns −1 → removed from the queue'],
				3: null,
				4: ['back', 'back', 'wake-up message → re-inserted'],
			},
		},
		{ name: 'Performance', when: 'after each step', every: 1, chip: ['collect', 'k2', 'collects the exposed KPIs'] },
	];
	const CHIP = (l, t) => {
		const lane = LANES[l];
		if (lane.special && t in lane.special) return lane.special[t];
		if (lane.at) return lane.at.includes(t) ? lane.chip : null;
		return t % lane.every === 0 ? lane.chip : null;
	};
	const EVN = [
		'configure() places the UEs and registers every module as an event at t = 0. The first step runs them all, in registration order.',
		'Only the every-second chain runs: fast fading, SINR and rate. Shadowing and cell selection keep their last values.',
		'Cell selection runs again, two seconds after the first time. A lightly loaded capacity cell switches off: its event returns −1 and leaves the queue.',
		'The every-second chain runs again. The sleeping cell is out of the queue.',
		'Cell selection runs again. The paired coverage cell needs capacity and puts the capacity cell’s event back in the queue.',
		'Shadowing runs again, five seconds after the first time. Each module keeps its own cadence on the same network state.',
	];
	const tl = $('tl');
	H('div', null, null, tl);
	T.forEach((t) => H('div', 'tl-h', t, tl));
	const cols = T.map(() => []);
	LANES.forEach((ln, l) => {
		const d = H('div', 'tl-l', null, tl);
		H('b', null, ln.name, d);
		H('span', null, ln.when, d);
		T.forEach((_, t) => {
			const c = H('div', 'tl-c', null, tl);
			cols[t].push(c);
			const ch = CHIP(l, t);
			if (ch) {
				const s = H('span', 'chip ' + ch[1], ch[0], c);
				s.title = ch[2];
				s.dataset.t = t;
			}
		});
	});
	const evPick = segment(
		$('ev-steps'),
		T.map((t, k) => ({ n: k + 1, t: t })),
		(k) => evShow(k),
		T.length - 1,
	);
	const evShow = (k) => {
		evPick(k);
		$('ev-narr').textContent = EVN[k];
		cols.forEach((cs, t) => cs.forEach((c) => c.classList.toggle('now', t === k)));
		tl.classList.add('fut');
		tl.querySelectorAll('.chip').forEach((s) => s.classList.toggle('later', Number(s.dataset.t) > k));
	};
	player($('ev-play'), T.length, evShow, 2400);
	evShow(T.length - 1);

	/* ---------- shutdown cycle ---------- */
	const CY = [
		{
			t: 'Low load',
			cap: 12,
			cov: 6,
			on: true,
			n: 'Night: the capacity cell carries 12% of its PRBs, its paired coverage cell 6%.',
		},
		{
			t: 'Shut down',
			cap: 0,
			cov: 19,
			on: false,
			cc: '12% + 6% ≤ 30% ✓',
			a1: 1,
			n: 'The pair together is under the threshold, so the carrier switches off. Its event returns −1 and leaves the queue; its UEs now load the coverage cell.',
		},
		{
			t: 'Congestion',
			cap: 0,
			cov: 78,
			on: false,
			vc: '78% > 70%: wake a cell',
			n: 'Evening: the coverage cell passes the 70% wake-up threshold.',
		},
		{
			t: 'Wake up',
			cap: 38,
			cov: 44,
			on: true,
			a2: 1,
			n: 'It sends a wake-up message and puts the capacity cell’s event back in the queue.',
		},
	];
	const cap = $('cy-cap'),
		cov = $('cy-cov');
	const setCell = (el, v, on, check) => {
		el.querySelector('.meter i').style.setProperty('--v', v + '%');
		el.querySelector('.ml b').textContent = v + '%';
		el.querySelector('.st').textContent = on ? 'ON' : 'OFF';
		el.classList.toggle('asleep', !on);
		el.classList.toggle('hot', v > 70);
		el.querySelector('.check').textContent = check || '';
	};
	const cyPick = segment(
		$('cy-steps'),
		CY.map((c, k) => ({ n: k + 1, t: c.t })),
		(k) => cyShow(k),
		0,
	);
	const cyShow = (k) => {
		const c = CY[k];
		cyPick(k);
		$('cy-narr').textContent = c.n;
		setCell(cap, c.cap, c.on, c.cc);
		setCell(cov, c.cov, true, c.vc);
		$('cy-a1').classList.toggle('on', !!c.a1);
		$('cy-a2').classList.toggle('on', !!c.a2);
	};
	player($('cy-play'), 4, cyShow, 2600);
	cyShow(0);

	/* ---------- speed ---------- */
	if (G) {
		const P = G.perf,
			ep = (e) => (e.configure_s + e.simulation_s).toFixed(2);
		$('sp-sub').textContent =
			'One episode with ' +
			P.platform.ues +
			' UEs. Building the simulator takes ' +
			P.init[0] +
			' to ' +
			P.init[1] +
			' s, once per run.';
		[
			[
				P.uma,
				'ITU-R M.2135 urban macro',
				ep(P.uma.episode.GiuliaStd),
				[String(P.uma.gpu_peak_MiB.GiuliaStd), 'MiB'],
				[P.uma.host_peak_GiB.GiuliaStd.toFixed(2), 'GiB'],
				1,
			],
			[
				P.ml,
				'3GPP TR 38.901 4G/5G multilayer',
				ep(P.ml.episode.GiuliaStd),
				[P.ml.gpu_peak_GiB.GiuliaStd.toFixed(2), 'GiB'],
				[P.ml.host_peak_GiB.GiuliaStd.toFixed(2), 'GiB'],
				0,
			],
		].forEach(([s, name, time, gpu, host, hl]) => {
			const c = H('div', 'card' + (hl ? ' hl' : ''), null, $('sp-cards'));
			const h = H('h3', null, name, c);
			H(
				'small',
				null,
				s.cells + ' cells · ' + s.layers + (s.layers > 1 ? ' layers' : ' layer') + ' · GiuliaStd preset',
				h,
			);
			const dl = H('dl', null, null, c);
			[
				['One episode', time, 's'],
				['GPU memory at peak', gpu[0], gpu[1]],
				['Host memory at peak', host[0], host[1]],
			].forEach(([t, v, u]) => {
				const d = H('div', null, null, dl);
				H('dt', null, t, d);
				const dd = H('dd', null, v, d);
				H('small', null, u, dd);
			});
		});
		const pl = P.platform;
		$('sp-plat').textContent =
			'Measured on ' +
			pl.gpu +
			'; ' +
			pl.cpu +
			', ' +
			pl.host_memory_GiB +
			' GiB of host memory; ' +
			pl.os +
			'; ' +
			pl.software +
			'. ' +
			pl.episodes +
			' episodes of ' +
			pl.steps_per_episode +
			' step.';
		// where one multilayer episode's time goes
		const rows = P.top.slice().sort((a, b) => b.GiuliaStd_ms - a.GiuliaStd_ms);
		const host = $('sp-chart'),
			hd = H('div', 'ch-head', null, host),
			tt = H('div', null, null, hd);
		H('h3', null, 'Where a multilayer episode’s time goes', tt);
		H(
			'p',
			null,
			'The 12 slowest modules of one 3GPP TR 38.901 multilayer episode, GiuliaStd preset, in ms. The precoded CSI-RS channel gain alone takes ' +
				(rows[0].GiuliaStd_ms / 1000).toFixed(2) +
				' s of the ' +
				P.ml.episode.GiuliaStd.simulation_s.toFixed(2) +
				' s of simulation.',
			tt,
		);
		const sb = H('div', 'svgbox', null, host),
			svg = S('svg', { role: 'img', 'aria-label': 'Bar chart of the 12 slowest modules of a multilayer episode' }, sb);
		svg.classList.add('vc');
		const mx = Math.max(...rows.map((r) => r.GiuliaStd_ms)),
			cnv = document.createElement('canvas').getContext('2d');
		const draw = () => {
			const W = host.clientWidth;
			svg.textContent = '';
			cnv.font = "600 13px 'Manrope Variable', Manrope, system-ui, sans-serif";
			const lw = Math.ceil(Math.max(...rows.map((r) => cnv.measureText(r.module).width))) + 12;
			const narrow = W < 560 || lw > W * 0.45;
			const labW = narrow ? 0 : lw,
				rowH = narrow ? 42 : 30,
				labH = narrow ? 18 : 0,
				top = 8,
				valW = 64,
				Hh = top + rows.length * rowH + 30;
			svg.setAttribute('viewBox', '0 0 ' + W + ' ' + Hh);
			svg.setAttribute('height', Hh);
			const x0 = labW + (narrow ? 4 : 12),
				x1 = W - valW,
				Xs = (v) => x0 + (v / mx) * (x1 - x0);
			[0, 500, 1000, 1500, 2000, 2500]
				.filter((v) => v <= mx * 1.02)
				.forEach((v) => {
					S('line', { x1: Xs(v), x2: Xs(v), y1: top, y2: Hh - 24, class: 'gl' }, svg);
					S('text', { x: Xs(v), y: Hh - 8, 'text-anchor': 'middle', class: 'tick' }, svg).textContent = String(v);
				});
			rows.forEach((r, i) => {
				const yT = top + i * rowH,
					yM = yT + labH + (rowH - labH) / 2,
					bh = 14;
				const g = S('g', { class: 'row', tabindex: 0, 'aria-label': r.module + ': ' + r.GiuliaStd_ms + ' ms' }, svg);
				S('rect', { x: 0, y: yT, width: W, height: rowH, rx: 6, class: 'rowbg' }, g);
				S(
					'text',
					{
						x: narrow ? 4 : labW,
						y: narrow ? yT + 13 : yM + 4.5,
						'text-anchor': narrow ? 'start' : 'end',
						class: 'lab',
					},
					g,
				).textContent = r.module;
				const b = Xs(r.GiuliaStd_ms),
					rr = 4,
					y = yM - bh / 2;
				const p = S(
					'path',
					{
						d:
							'M' +
							x0 +
							',' +
							y +
							' H' +
							(b - rr) +
							' Q' +
							b +
							',' +
							y +
							' ' +
							b +
							',' +
							(y + rr) +
							' V' +
							(y + bh - rr) +
							' Q' +
							b +
							',' +
							(y + bh) +
							' ' +
							(b - rr) +
							',' +
							(y + bh) +
							' H' +
							x0 +
							' Z',
						class: 'bar',
						fill: i === 0 ? 'var(--y)' : 'var(--ink)',
						stroke: i === 0 ? 'var(--g-on-mark)' : 'none',
						'stroke-width': i === 0 ? 1.5 : 0,
					},
					g,
				);
				p.style.setProperty('--i', i);
				const v = S('text', { x: b + 6, y: yM + 4.5, class: 'val mk2' }, g);
				v.textContent = r.GiuliaStd_ms.toFixed(0);
				v.style.setProperty('--i', i);
				const tipb = (t) => {
					H('b', null, r.module, t);
					H('div', null, 'GiuliaStd ' + r.GiuliaStd_ms.toFixed(2) + ' ms', t);
					H('div', null, 'GiuliaMfl ' + r.GiuliaMfl_ms.toFixed(2) + ' ms', t);
				};
				g.addEventListener('pointermove', (e) => {
					g.classList.add('on');
					tipAt(tipb, e.clientX, e.clientY);
				});
				g.addEventListener('pointerleave', () => {
					g.classList.remove('on');
					tipOff();
				});
				g.addEventListener('focus', () => {
					const q = g.getBoundingClientRect();
					tipAt(tipb, q.left + q.width * 0.5, q.top);
				});
				g.addEventListener('blur', tipOff);
			});
		};
		charts.push({ host: host, draw: draw, svg: svg, w: 0 });
		const d = H('details', 'tv', null, host);
		H('summary', null, 'Numbers in a table', d);
		const tw = H('div', 'tblw', null, d),
			tb = H('table', 'tbl', null, tw),
			tr = H('tr', null, null, H('thead', null, null, tb));
		['Module', 'GiuliaStd, ms', 'GiuliaMfl, ms'].forEach((t, i) => H('th', i ? 'num' : null, t, tr));
		const bd = H('tbody', null, null, tb);
		rows.forEach((r) => {
			const x = H('tr', null, null, bd);
			H('td', null, r.module, x);
			H('td', 'num', r.GiuliaStd_ms.toFixed(2), x);
			H('td', 'num', r.GiuliaMfl_ms.toFixed(2), x);
		});
	}

	/* ---------- ComBO ---------- */
	if (G) {
		const C = G.combo.scenarios,
			mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
		const pc = mean(C.map((s) => s.rows.ComBO.power)),
			pb = mean(C.map((s) => s.rows.BO.power)),
			pn = mean(C.map((s) => s.rows['No CS'].power));
		[
			[
				((pc / pb - 1) * 100).toFixed(2) + '%',
				'terrestrial power against global Bayesian optimization, average of four scenarios',
				1,
			],
			[((pc / pn - 1) * 100).toFixed(2) + '%', 'against no carrier shutdown, every cell on', 0],
			[
				String(G.combo.cells),
				'terrestrial cells, under a HAPS',
				0,
			],
		].forEach(([v, t, hl]) => {
			const li = H('li', hl ? 'hl' : null, null, $('cb-kf'));
			const b = H('b', null, null, li);
			H('span', null, v.replace('-', '−'), b);
			li.append(t);
		});
		const host = $('cb-chart'),
			hd = H('div', 'ch-head', null, host),
			tt = H('div', null, null, hd);
		H('h3', null, 'Normalized terrestrial power, by scenario', tt);
		H(
			'p',
			null,
			'Share of the power range drawn by the 114 terrestrial cells; lower is less power. Each scenario: a traffic level and an hour.',
			tt,
		);
		const SER = [
			['No CS', 'no carrier shutdown', 'var(--pool)'],
			['BO', 'global BO', 'var(--blue)'],
			['ComBO', 'ComBO', 'var(--y)'],
		];
		const lg = H('ul', 'legend', null, hd);
		SER.forEach((s) => {
			const li = H('li', null, null, lg);
			const sw = H('span', 'sw', null, li);
			sw.style.background = s[2];
			if (s[0] === 'ComBO') sw.style.boxShadow = 'inset 0 0 0 2px #101418';
			li.append(s[1]);
		});
		const sb = H('div', 'svgbox', null, host),
			svg = S(
				'svg',
				{
					role: 'img',
					'aria-label':
						'Dot chart of the normalized terrestrial power of no shutdown, global BO and ComBO in four scenarios',
				},
				sb,
			);
		svg.classList.add('vc');
		const lab = (s) => s.traffic[0].toUpperCase() + s.traffic.slice(1) + ' traffic · ' + s.hour + ':00';
		const draw = () => {
			const W = host.clientWidth;
			svg.textContent = '';
			const narrow = W < 560;
			const labW = narrow ? 0 : 170,
				rowH = narrow ? 58 : 46,
				labH = narrow ? 18 : 0,
				top = 10,
				valW = 110,
				Hh = top + C.length * rowH + 46;
			svg.setAttribute('viewBox', '0 0 ' + W + ' ' + Hh);
			svg.setAttribute('height', Hh);
			const x0 = labW + (narrow ? 8 : 16),
				x1 = W - valW,
				Xs = (v) => x0 + v * (x1 - x0);
			[0, 0.2, 0.4, 0.6, 0.8, 1].forEach((v) => {
				S('line', { x1: Xs(v), x2: Xs(v), y1: top, y2: Hh - 40, class: 'gl' }, svg);
				S('text', { x: Xs(v), y: Hh - 24, 'text-anchor': 'middle', class: 'tick' }, svg).textContent = String(v);
			});
			C.forEach((s, i) => {
				const yT = top + i * rowH,
					yM = yT + labH + (rowH - labH) / 2;
				const g = S('g', { class: 'row', tabindex: 0 }, svg);
				S('rect', { x: 0, y: yT, width: W, height: rowH, rx: 6, class: 'rowbg' }, g);
				S(
					'text',
					{
						x: narrow ? 4 : labW,
						y: narrow ? yT + 13 : yM + 4.5,
						'text-anchor': narrow ? 'start' : 'end',
						class: 'lab',
					},
					g,
				).textContent = lab(s);
				const r = s.rows,
					lo = Math.min(r.ComBO.power, r.BO.power),
					hi = Math.max(r.ComBO.power, r.BO.power, r['No CS'].power);
				const ln = S(
					'line',
					{ x1: Xs(lo), x2: Xs(hi), y1: yM, y2: yM, stroke: 'var(--axis)', 'stroke-width': 2, class: 'mk2' },
					g,
				);
				ln.style.setProperty('--i', i);
				SER.forEach(([k, , c]) => {
					const dot = S(
						'circle',
						{
							cx: Xs(r[k].power),
							cy: yM,
							r: k === 'ComBO' ? 7 : 6,
							fill: c,
							stroke: k === 'ComBO' ? 'var(--g-on-mark)' : 'var(--bg)',
							'stroke-width': 2,
							class: 'mk2',
						},
						g,
					);
					dot.style.setProperty('--i', i);
				});
				const red = ((r.ComBO.power / r.BO.power - 1) * 100).toFixed(1).replace('-', '−') + '% vs BO';
				const v = S('text', { x: x1 + 12, y: yM + 4.5, class: 'val mk2' }, g);
				v.textContent = red;
				v.style.setProperty('--i', i);
				g.setAttribute(
					'aria-label',
					lab(s) +
						': no shutdown ' +
						r['No CS'].power.toFixed(3) +
						', global BO ' +
						r.BO.power.toFixed(3) +
						', ComBO ' +
						r.ComBO.power.toFixed(3),
				);
				const tipb = (t) => {
					H('b', null, lab(s), t);
					SER.forEach(([k, n, c]) => {
						const q = H('div', 'r', null, t);
						const sw = H('i', null, null, q);
						sw.style.background = c;
						q.append(n + ': power ' + r[k].power.toFixed(3) + ' · ' + +r[k].active_cells.toFixed(2) + ' cells on');
					});
					H(
						'div',
						null,
						'Reward: ComBO ' + r.ComBO.reward.toFixed(3) + ', global BO ' + r.BO.reward.toFixed(3),
						t,
					).style.color = 'var(--sl)';
				};
				g.addEventListener('pointermove', (e) => {
					g.classList.add('on');
					tipAt(tipb, e.clientX, e.clientY);
				});
				g.addEventListener('pointerleave', () => {
					g.classList.remove('on');
					tipOff();
				});
				g.addEventListener('focus', () => {
					const q = g.getBoundingClientRect();
					tipAt(tipb, q.left + q.width * 0.5, q.top);
				});
				g.addEventListener('blur', tipOff);
			});
			S('text', { x: x1, y: Hh - 2, 'text-anchor': 'end', class: 'axt' }, svg).textContent = 'normalized power';
		};
		charts.push({ host: host, draw: draw, svg: svg, w: 0 });
		const d = H('details', 'tv', null, host);
		H('summary', null, 'Numbers in a table', d);
		const tw = H('div', 'tblw', null, d),
			tb = H('table', 'tbl', null, tw),
			tr = H('tr', null, null, H('thead', null, null, tb));
		['Scenario', 'Method', 'Reward', 'Cells on', 'Power', 'Mean satisfaction', '5th percentile'].forEach((t, i) =>
			H('th', i > 1 ? 'num' : null, t, tr),
		);
		const bd = H('tbody', null, null, tb);
		C.forEach((s) =>
			SER.slice()
				.reverse()
				.forEach(([k, n]) => {
					const r = s.rows[k],
						x = H('tr', null, null, bd);
					[
						lab(s),
						n,
						r.reward.toFixed(3),
						String(+r.active_cells.toFixed(2)),
						r.power.toFixed(3),
						r.sat_mean.toFixed(2),
						r.sat_p5.toFixed(2),
					].forEach((v, i) => H('td', i > 1 ? 'num' : null, v, x));
				}),
		);
		H(
			'p',
			'cap',
			'Global BO and ComBO: averages of ' +
				G.combo.runs +
				' runs, evaluated in an environment the optimization never saw. Satisfaction: the share of its demanded rate a UE gets.',
			host,
		);
	}

	/* ---------- Python ---------- */
	const PY = [
		['import numpy as np'],
		['from examples.giulia_EV import get_giulia_class'],
		[''],
		['Giulia = get_giulia_class("GiuliaStd")'],
		['g = Giulia("GiuliaStd", "ITU_R_M2135_UMa")', '19 sites, 57 cells, 570 UEs'],
		[''],
		['g.configure(0, 1e6)', 'episode 0, lasting one second'],
		['rate = np.asarray(g.run_simulation(0, 1e6))', 'throughput of each UE, in Mbps'],
		['print(f"{rate.size} UEs, mean {rate.mean():.2f} Mbps")'],
	];
	const colw = Math.max(...PY.filter((l) => l[1]).map((l) => l[0].length)) + 4,
		py = $('py');
	PY.forEach((l, i) => {
		py.append(l[1] ? l[0].padEnd(colw) : l[0]);
		if (l[1]) H('span', 'c', '# ' + l[1], py);
		if (i < PY.length - 1) py.append('\n');
	});
	$('copy').addEventListener('click', async () => {
		try {
			await navigator.clipboard.writeText(PY.map((l) => l[0]).join('\n'));
			$('copy').textContent = 'Copied';
		} catch (e) {
			$('copy').textContent = 'Select and copy';
		}
		setTimeout(() => {
			$('copy').textContent = 'Copy';
		}, 1800);
	});

	/* ---------- layout ---------- */
	const io2 =
		'IntersectionObserver' in window && !calm.matches
			? new IntersectionObserver(
					(es) =>
						es.forEach((e) => {
							if (e.isIntersecting) {
								e.target.classList.add('go');
								io2.unobserve(e.target);
							}
						}),
					{ threshold: 0.15 },
				)
			: null;
	charts.forEach((c) => {
		if (io2) io2.observe(c.svg);
		else c.svg.classList.add('go');
	});
	const all = () => {
		diagrams.forEach((d) => d());
		charts.forEach((c) => {
			const w = c.host.clientWidth;
			if (w !== c.w) {
				c.w = w;
				c.draw();
			}
		});
	};
	let skip = true;
	const ro = new ResizeObserver(() => {
		if (skip) {
			skip = false;
			return;
		}
		all();
	});
	const fontsReady =
		document.fonts && document.fonts.ready
			? Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 700))])
			: Promise.resolve();
	charts.forEach((c) => {
		c.w = c.host.clientWidth;
		c.draw();
	});
	fontsReady.then(() => {
		all();
		ro.observe(document.body);
	});
}
