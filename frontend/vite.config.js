import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Fail instead of silently picking another port: the backend's CORS setting
    // allows http://localhost:5173 specifically.
    strictPort: true,
  },
})
