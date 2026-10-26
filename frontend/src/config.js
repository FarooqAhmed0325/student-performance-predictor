// Vite replaces import.meta.env.VITE_API_URL at build time (see .env.example).
const configured = import.meta.env.VITE_API_URL || 'http://localhost:8000'

// Remove trailing slashes so `${API_BASE_URL}/predict` never has a double slash.
export const API_BASE_URL = configured.replace(/\/+$/, '')
