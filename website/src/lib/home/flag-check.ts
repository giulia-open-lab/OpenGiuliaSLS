/* How a value written after `plots:` reaches the simulator. yaml.safe_load reads it (YAML 1.1 scalars),
   InputConfig.run() leaves out entries that are null and passes the rest as `--key=value` text, and the entry point's
   argparse option has type=bool, so any non-empty text is true. Checked against PyYAML and argparse. */

type Scalar = { kind: 'null' } | { kind: 'bool'; value: boolean } | { kind: 'number'; text: string } | { kind: 'string'; value: string };

const NULLS = new Set(['', '~', 'null', 'Null', 'NULL']);
const TRUE = new Set(['true', 'True', 'TRUE', 'yes', 'Yes', 'YES', 'on', 'On', 'ON']);
const FALSE = new Set(['false', 'False', 'FALSE', 'no', 'No', 'NO', 'off', 'Off', 'OFF']);

function readYaml(raw: string): Scalar {
	// A comment ends the value unless the value is quoted
	const v = (/^\s*['"]/.test(raw) ? raw : raw.replace(/(^|\s)#.*$/, '')).trim();
	if (NULLS.has(v)) return { kind: 'null' };
	if (TRUE.has(v)) return { kind: 'bool', value: true };
	if (FALSE.has(v)) return { kind: 'bool', value: false };
	const quoted = v.match(/^'(.*)'$|^"(.*)"$/);
	if (quoted) return { kind: 'string', value: quoted[1] ?? quoted[2] ?? '' };
	if (/^[-+]?\d+$/.test(v)) return { kind: 'number', text: String(parseInt(v, 10)) };
	if (/^[-+]?(\d+\.\d*|\.\d+)([eE][-+]?\d+)?$/.test(v)) return { kind: 'number', text: String(parseFloat(v)).replace(/^(-?\d+)$/, '$1.0') };
	return { kind: 'string', value: v };
}

/** The text Python's str() gives the loaded value, as it appears after `--plots=`. */
function asText(s: Exclude<Scalar, { kind: 'null' }>): string {
	if (s.kind === 'bool') return s.value ? 'True' : 'False';
	if (s.kind === 'number') return s.text;
	return s.value;
}

export function mountFlagCheck(root: HTMLElement) {
	const input = root.querySelector<HTMLInputElement>('input')!;
	const result = root.querySelector<HTMLElement>('.g-flag-result')!;
	const fix = root.querySelector<HTMLButtonElement>('[data-fix]')!;

	function render() {
		const s = readYaml(input.value);
		result.textContent = '';
		const code = (t: string) => Object.assign(document.createElement('code'), { textContent: t });
		const bold = (t: string) => Object.assign(document.createElement('b'), { textContent: t });
		if (s.kind === 'null') {
			result.append('Left out, so the default applies: ', bold('False'), ', plots off.');
			root.dataset.on = 'false';
		} else {
			const text = asText(s);
			const on = text.length > 0;
			result.append('Passed as ', code(`--plots=${text}`), ', which reads as ', bold(on ? 'True' : 'False'), on ? ': plots on.' : ': plots off.');
			root.dataset.on = String(on);
		}
		fix.disabled = s.kind === 'null';
	}
	input.addEventListener('input', render);
	fix.addEventListener('click', () => {
		input.value = '';
		render();
		input.focus();
	});
	render();
}
