// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { visit } from 'unist-util-visit';
import { SITE, BASE, REPO } from './src/site.mjs';

/**
 * Markdown links written as site paths ("/reference/output/") get the base path, so the
 * pages can link to each other without knowing where the site is deployed.
 */
function remarkBaseLinks() {
	return (tree) => {
		visit(tree, 'link', (node) => {
			if (node.url.startsWith('/') && !node.url.startsWith(BASE + '/')) {
				node.url = BASE + node.url;
			}
		});
	};
}

export default defineConfig({
	site: SITE,
	base: BASE,
	markdown: {
		processor: unified({ remarkPlugins: [remarkMath, remarkBaseLinks], rehypePlugins: [rehypeKatex] }),
	},
	integrations: [
		starlight({
			title: 'Giulia',
			description:
				'Giulia is an event-driven system-level simulator for radio access networks, with GPU-accelerated 3GPP and ITU-R channel models and interfaces for optimization agents.',
			social: [{ icon: 'github', label: 'Giulia on GitHub', href: REPO }],
			editLink: { baseUrl: `${REPO}/edit/main/website/` },
			favicon: '/favicon.svg',
			logo: { src: './src/assets/giulia-mark.svg' },
			credits: false,
			tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
			customCss: [
				'./src/styles/fonts.css',
				'./src/styles/theme.css',
				'./src/styles/figures.css',
				'katex/dist/katex.min.css',
			],
			components: {
				Footer: './src/components/overrides/Footer.astro',
				Hero: './src/components/overrides/Hero.astro',
			},
			expressiveCode: {
				themes: ['github-dark-dimmed', 'github-light'],
				styleOverrides: {
					borderRadius: '12px',
					borderColor: 'var(--g-hair)',
					codeFontFamily: "'IBM Plex Mono', ui-monospace, monospace",
					uiFontFamily: "'Manrope Variable', Manrope, system-ui, sans-serif",
				},
			},
			sidebar: [
				{
					label: 'Getting started',
					items: [
						{ label: 'Install Giulia', slug: 'start' },
						{ label: 'First simulation', slug: 'start/first-simulation' },
					],
				},
				{
					label: 'Examples',
					items: [{ autogenerate: { directory: 'examples' } }],
				},
				{
					label: 'Reference manual',
					items: [
						{ label: 'Architecture', slug: 'reference/architecture' },
						{ label: 'Initialization', slug: 'reference/initialization' },
						{ label: 'Processing and events', slug: 'reference/processing' },
						{ label: 'Models and channels', slug: 'reference/models' },
						{ label: 'Configuration', slug: 'reference/configuration' },
						{ label: 'Output and SaveAble', slug: 'reference/output' },
						{ label: 'Dedalo', slug: 'reference/dedalo' },
						{ label: 'Energy efficiency', slug: 'reference/energy-efficiency' },
						{ label: 'Performance', slug: 'reference/performance' },
					],
				},
				{ label: 'Capabilities and limitations', slug: 'capabilities' },
				{
					label: 'API reference',
					collapsed: true,
					items: [{ autogenerate: { directory: 'api' } }],
				},
				{
					label: 'Research',
					items: [
						{ label: 'Publications', slug: 'publications' },
						{ label: 'ComBO', slug: 'combo' },
						{ label: 'HAPS as a Hypercell', slug: 'research/haps-hypercell' },
						{ label: '6G on a real network', slug: 'research/fr3-real-deployment' },
						{ label: 'Multi-layer 6G', slug: 'research/fr3-multilayer' },
					],
				},
			],
		}),
	],
});
