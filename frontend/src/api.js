import axios from 'axios';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:5001';

// Same contract as app.py and backend_fastapi.py:
// multipart field "image" (6-band Sentinel-2 GeoTIFF), optional "truth" (mask GeoTIFF).
export async function predictImage(scene, truth) {
  const formData = new FormData();
  formData.append('image', scene);
  if (truth) formData.append('truth', truth);
  try {
    const response = await axios.post(`${API_URL}/predict`, formData);
    return response.data;
  } catch (err) {
    const d = err.response && err.response.data;
    throw new Error((d && (d.error || d.detail)) || err.message);
  }
}
