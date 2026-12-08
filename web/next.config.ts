import type { NextConfig } from 'next';
const config:NextConfig={async rewrites(){return [{source:'/api/:path*',destination:(process.env.KNEEWS_API||'http://127.0.0.1:8200')+'/api/:path*'}]}};
export default config;
