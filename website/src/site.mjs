// Site-wide constants shared by astro.config.mjs and the components.
export const SITE = 'https://giulia-open-lab.github.io';
export const BASE = '/OpenGiuliaSLS';
export const REPO = 'https://github.com/giulia-open-lab/OpenGiuliaSLS';
export const CLONE_URL = `${REPO}.git`;

/** A site path ("/start/") with the base path in front, for links built in components. */
export const href = (path) => BASE + path;
