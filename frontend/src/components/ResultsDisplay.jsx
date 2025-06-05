import React from 'react';
import { Box, Typography, Card, CardContent, CardMedia, Grid } from '@mui/material';

export default function ResultsDisplay({ image, mask, metrics }) {
  return (
    <Box mt={4}>
      <Grid container spacing={2} justifyContent="center">
        <Grid item>
          <Card>
            <CardContent>
              <Typography variant="subtitle1">Input Image</Typography>
              <CardMedia
                component="img"
                height="256"
                image={image}
                alt="Input"
                sx={{ objectFit: 'contain', maxWidth: 256 }}
              />
            </CardContent>
          </Card>
        </Grid>
        <Grid item>
          <Card>
            <CardContent>
              <Typography variant="subtitle1">Predicted Mask</Typography>
              <CardMedia
                component="img"
                height="256"
                image={`data:image/png;base64,${mask}`}
                alt="Mask"
                sx={{ objectFit: 'contain', maxWidth: 256 }}
              />
            </CardContent>
          </Card>
        </Grid>
      </Grid>
      {metrics && (
        <Box mt={2} textAlign="center">
          <Typography variant="body1">Metrics:</Typography>
          <pre style={{ textAlign: 'left', display: 'inline-block' }}>{JSON.stringify(metrics, null, 2)}</pre>
        </Box>
      )}
    </Box>
  );
} 