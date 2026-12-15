import React from 'react';
import { Box, Typography, Card, CardContent, CardMedia, Grid } from '@mui/material';

const png = (b64) => `data:image/png;base64,${b64}`;

function Stat({ value, label }) {
  return (
    <Card variant="outlined">
      <CardContent>
        <Typography variant="h5">{value}</Typography>
        <Typography variant="body2" color="text.secondary">{label}</Typography>
      </CardContent>
    </Card>
  );
}

export default function ResultsDisplay({ result }) {
  const m = result.metrics;
  const stats = [
    [`${m.water_percentage.toFixed(2)}%`, 'Water cover'],
    [`${m.water_area_km2.toFixed(2)} km²`, 'Water area'],
    [m.mean_confidence.toFixed(3), 'Mean confidence'],
    m.water_iou !== undefined
      ? [m.water_iou.toFixed(3), `Water IoU vs truth (MNDWI ${m.mndwi_water_iou.toFixed(3)})`]
      : [`${(m.agreement_with_mndwi * 100).toFixed(1)}%`, 'Agreement with MNDWI'],
  ];
  const images = [
    ['rgb', 'True colour (B4, B3, B2)'],
    ['mask', 'DeepWaterNet water mask'],
    ['overlay', 'Overlay'],
    ['mndwi_mask', 'MNDWI > 0 baseline'],
  ];

  return (
    <Box mt={4}>
      <Grid container spacing={2}>
        {stats.map(([v, l]) => (
          <Grid size={{ xs: 6, md: 3 }} key={l}><Stat value={v} label={l} /></Grid>
        ))}
      </Grid>
      <Grid container spacing={2} mt={1}>
        {images.map(([key, caption]) => (
          <Grid size={{ xs: 12, sm: 6 }} key={key}>
            <Card variant="outlined">
              <CardMedia component="img" image={png(result[key])} alt={caption}
                sx={{ imageRendering: 'pixelated', bgcolor: 'black' }} />
              <CardContent sx={{ py: 1 }}>
                <Typography variant="body2" color="text.secondary">{caption}</Typography>
              </CardContent>
            </Card>
          </Grid>
        ))}
      </Grid>
      <Typography variant="caption" color="text.secondary" display="block" mt={1}>
        {m.width}×{m.height} px · processed in {m.processing_seconds}s
      </Typography>
    </Box>
  );
}
