import React from 'react';
import { render, screen } from '@testing-library/react';
import App from './App';

test('renders the upload prompt', () => {
  render(<App />);
  expect(screen.getByText(/Drop a Sentinel-2 GeoTIFF/i)).toBeInTheDocument();
});
