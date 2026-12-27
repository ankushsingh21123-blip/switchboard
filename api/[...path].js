// Vercel serverless entry point. Every /api/* request lands here and is handed to
// the same request handler the local Node server uses, without opening a socket.
import { createApp, loadRouter } from '../server.js';

let app;
export default async function handler(req, res) {
  if (!app) app = createApp(await loadRouter());
  app.emit('request', req, res);
}
