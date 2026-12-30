import {defineConfig} from '@playwright/test';
import path from 'node:path';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
import {existsSync} from 'node:fs';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const edge='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
export default defineConfig({
  testDir:'./qa', workers:1, reporter:'list',
  use:{baseURL:'http://127.0.0.1:8123',headless:true,
    viewport:{width:Number(process.env.QUASARIX_QA_WIDTH||1280),height:Number(process.env.QUASARIX_QA_HEIGHT||720)},
    launchOptions:existsSync(edge)?{executablePath:edge}:{}},
  webServer:{command:'.venv-gpu\\Scripts\\python.exe -m uvicorn quasarix.server:app --host 127.0.0.1 --port 8123',
    cwd:root, url:'http://127.0.0.1:8123/api/health', reuseExistingServer:false,
    env:{QUASARIX_DATA:path.join(os.tmpdir(),'quasarix-qa-'+process.pid)}}
});

