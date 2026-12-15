import React, { useRef, useState } from 'react';
import { Box, Typography } from '@mui/material';

export default function UploadArea({ onFileSelected, file }) {
  const fileInputRef = useRef();
  const [over, setOver] = useState(false);

  const pick = (files) => {
    if (files && files[0]) onFileSelected(files[0]);
  };

  return (
    <Box
      onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files); }}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onClick={() => fileInputRef.current.click()}
      sx={{
        border: '2px dashed',
        borderColor: over ? 'primary.main' : 'divider',
        bgcolor: over ? 'action.hover' : 'transparent',
        borderRadius: 2, p: 4, textAlign: 'center', cursor: 'pointer', mb: 2,
      }}
    >
      <Typography variant="h6" color="primary">
        Drop a Sentinel-2 GeoTIFF or click to choose
      </Typography>
      <Typography variant="body2" color="text.secondary">
        {file ? `${file.name} (${(file.size / 1e6).toFixed(1)} MB)` : '6 bands: B2, B3, B4, B8, B11, B12 at 10 m'}
      </Typography>
      <input
        type="file"
        accept=".tif,.tiff"
        ref={fileInputRef}
        style={{ display: 'none' }}
        onChange={(e) => pick(e.target.files)}
      />
    </Box>
  );
}
