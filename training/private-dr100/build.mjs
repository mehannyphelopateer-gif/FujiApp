import {build} from 'vite'
import react from '@vitejs/plugin-react'
import tw from '@tailwindcss/vite'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
const edits=process.argv.includes("--edits")
const color=process.argv.includes('--color')
const shadows=color || process.argv.includes('--shadows')
const automatic=shadows || process.argv.includes('--auto-exposure')
if(automatic && edits)throw Error('Choose one exposure mode')
const adaptive=automatic || edits || process.argv.includes('--adaptive')
const plain=process.argv.includes('--source-color')
const dir=fileURLToPath(new URL('.',import.meta.url))
await build({configFile:false,envFile:false,publicDir:false,plugins:[{name:'limit-css',enforce:'pre',transform(s,id){if(id.endsWith('/src/index.css'))return s.replace('@import "tailwindcss";','@import "tailwindcss" source(none);\n@source "./**/*.{ts,tsx}";')}},react(),tw(),{name:'local',transformIndexHtml:s=>s.replace(/<link[^>]*>/gs,tag=>tag.includes('/assets/')?tag:'').replace(/<title>.*?<\/title>/,'<title>FujiApp · Private test</title>'),transform(s,id){if(id.endsWith('/AppShell.tsx'))return s.replace('setExperimental] = useState(false)','setExperimental] = useState(true)')}}],define:{'__COLOR__':JSON.stringify(color),'__SHADOWS__':JSON.stringify(shadows),'__AUTO_EXPOSURE__':JSON.stringify(automatic),'__EDITS__':JSON.stringify(edits),'__ADAPTIVE__':JSON.stringify(adaptive),'__SOURCE_COLOR__':JSON.stringify(plain),'import.meta.env.VITE_EXPERIMENTAL_PROCESSOR':'"1"'},resolve:{alias:[{find:'@/components/viewer/ExperimentalRawPreview',replacement:resolve(dir,'Private.tsx')},{find:'@',replacement:resolve('src')}]},build:{outDir:resolve(dir,color?'color-site':shadows?'shadow-site':automatic?'auto-site':edits?'edits-site':adaptive?'adaptive-site':plain?'corrected-site':'site'),emptyOutDir:true}})
