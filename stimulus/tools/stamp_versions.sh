#!/bin/sh
# Used by .github/workflows/pages.yml: stamp asset URLs with the commit (tools/stamp_versions.sh <version> <site dir>)
# so a page cached by a CDN or browser never loads files from two different versions.
V="$1"; S="$2"
sed -i -E "s#href=\"style\.css\"#href=\"style.css?v=$V\"#; s#src=\"app\.js\"#src=\"app.js?v=$V\"#" "$S/index.html"
sed -i "s#^const ASSET_V = \"\";#const ASSET_V = \"$V\";#" "$S/app.js"
sed -i "s#new Worker(\"worker.js?engine=\"#new Worker(\"worker.js?v=$V\&engine=\"#" "$S/app.js"
sed -i -E "s#importScripts\(\`engine/emotion-\\\$\{self.EW_ENGINE\}.js\`\)#importScripts(\`engine/emotion-\${self.EW_ENGINE}.js?v=$V\`)#; s#importScripts\(\"host\.js\"\)#importScripts(\"host.js?v=$V\")#" "$S/worker.js"
sed -i "s#new URL(\"engine/\" + p, self.location.href).href#new URL(\"engine/\" + p + \"?v=$V\", self.location.href).href#" "$S/host.js"
sed -i "s#register(\"coi-sw.js\")#register(\"coi-sw.js?v=$V\")#" "$S/index.html"
