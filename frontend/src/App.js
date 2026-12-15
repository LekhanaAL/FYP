import React, { useState } from 'react';
import { Container, Typography, CircularProgress, Alert, Button, Stack } from '@mui/material';
import UploadArea from './components/UploadArea';
import ResultsDisplay from './components/ResultsDisplay';
import { predictImage } from './api';

function App() {
  const [scene, setScene] = useState(null);
  const [truth, setTruth] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileSelected = (file) => {
    setScene(file);
    setResult(null);
    setError(null);
  };

  const handlePredict = async () => {
    if (!scene) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await predictImage(scene, truth));
    } catch (err) {
      setError(err.message);
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Container maxWidth="lg" sx={{ py: 4 }}>
      <Typography variant="h4" gutterBottom>DeepWaterNet</Typography>
      <Typography color="text.secondary" gutterBottom>
        Surface-water segmentation for 6-band Sentinel-2 L2A GeoTIFFs.
      </Typography>
      <UploadArea onFileSelected={handleFileSelected} file={scene} />
      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} alignItems="center">
        <Button component="label" variant="outlined">
          {truth ? `Truth: ${truth.name}` : 'Add ground-truth mask (optional)'}
          <input hidden type="file" accept=".tif,.tiff" onChange={(e) => setTruth(e.target.files[0] || null)} />
        </Button>
        <Button variant="contained" onClick={handlePredict} disabled={!scene || loading}>
          {loading ? <CircularProgress size={20} color="inherit" /> : 'Predict'}
        </Button>
      </Stack>
      {error && <Alert severity="error" sx={{ mt: 2 }}>{error}</Alert>}
      {result && <ResultsDisplay result={result} />}
    </Container>
  );
}

export default App;
