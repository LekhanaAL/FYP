import React, { useRef } from 'react';
import { Box, Button, Typography } from '@mui/material';

export default function UploadArea({ onFileSelected }) {
  const fileInputRef = useRef();

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      onFileSelected(e.target.files[0]);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onFileSelected(e.dataTransfer.files[0]);
    }
  };

  return (
    <Box
      onDrop={handleDrop}
      onDragOver={(e) => e.preventDefault()}
      sx={{
        border: '2px dashed #1976d2',
        borderRadius: 2,
        p: 4,
        textAlign: 'center',
        cursor: 'pointer',
        mb: 2,
      }}
      onClick={() => fileInputRef.current.click()}
    >
      <Typography variant="h6" color="primary">
        Drag & Drop or Click to Upload Image
      </Typography>
      <input
        type="file"
        accept="image/*"
        ref={fileInputRef}
        style={{ display: 'none' }}
        onChange={handleFileChange}
      />
    </Box>
  );
} 