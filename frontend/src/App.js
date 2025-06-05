import React, { useState } from 'react';
import { Container, Typography, CircularProgress, Alert } from '@mui/material';
import UploadArea from './components/UploadArea';
import ResultsDisplay from './components/ResultsDisplay';
import { predictImage } from './api';
import axios from 'axios';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [mask, setMask] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileSelected = (file) => {
    setSelectedFile(file);
    setMask(null);
    setMetrics(null);
    setError(null);
    const reader = new FileReader();
    reader.onload = (e) => setImagePreview(e.target.result);
    reader.readAsDataURL(file);
  };

  const handlePredict = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      const response = await axios.post('http://localhost:5001/predict', formData, { headers: { 'Content-Type': 'multipart/form-data' } });
      const result = response.data;
      setMask(result.mask);
      setMetrics(result.metrics);
    } catch (err) {
      setError('Prediction failed. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <Container maxWidth="md" sx={{ py: 4 }}>
      <Typography variant="h4" align="center" gutterBottom>
        DeepWaterNet Segmentation Demo
      </Typography>
      <UploadArea onFileSelected={handleFileSelected} />
      {selectedFile && (
        <>
          <img
            src={imagePreview}
            alt="Preview"
            style={{ maxWidth: 256, display: 'block', margin: '0 auto 16px' }}
          />
          <button onClick={handlePredict} disabled={loading} style={{ display: 'block', margin: '0 auto' }}>
            Predict
          </button>
        </>
      )}
      {loading && <CircularProgress sx={{ display: 'block', mx: 'auto', my: 2 }} />}
      {error && <Alert severity="error">{error}</Alert>}
      {mask && (
        <ResultsDisplay image={imagePreview} mask={mask} metrics={metrics} />
      )}
    </Container>
  );
}

export default App; 