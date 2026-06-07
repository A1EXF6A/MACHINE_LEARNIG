import { createTheme } from '@mui/material/styles';

const theme = createTheme({
  palette: {
    mode: 'dark',
    primary: {
      main: '#2196f3',      // Azul informativo / principal
      light: '#64b5f6',
      dark: '#1976d2',
    },
    secondary: {
      main: '#4caf50',    // Verde para resultados positivos
      light: '#81c784',
      dark: '#388e3c',
    },
    warning: {
      main: '#ff9800',     // Naranja para advertencias / reabastecimientos
      light: '#ffb74d',
      dark: '#f57c00',
    },
    error: {
      main: '#f44336',
      light: '#e57373',
      dark: '#d32f2f',
    },
    info: {
      main: '#00bcd4',
      light: '#4dd0e1',
      dark: '#0097a7',
    },
    background: {
      default: '#0a192f',  // Azul marino profundo y premium
      paper: '#112240',    // Azul marino ligeramente más claro para elevación
    },
    text: {
      primary: '#e6f1ff',
      secondary: '#8892b0',
    },
  },
  typography: {
    fontFamily: '"Outfit", "Inter", "Roboto", "Helvetica", "Arial", sans-serif',
    h1: {
      fontWeight: 700,
    },
    h2: {
      fontWeight: 700,
    },
    h3: {
      fontWeight: 600,
    },
    h4: {
      fontWeight: 600,
    },
    h5: {
      fontWeight: 600,
    },
    h6: {
      fontWeight: 600,
    },
    button: {
      textTransform: 'none',
      fontWeight: 600,
    },
  },
  shape: {
    borderRadius: 12,
  },
  components: {
    MuiCard: {
      styleOverrides: {
        root: {
          backgroundImage: 'none',
          boxShadow: '0 4px 20px 0 rgba(0,0,0,0.25)',
          border: '1px solid rgba(255, 255, 255, 0.05)',
          transition: 'all 0.3s ease-in-out',
          '&:hover': {
            boxShadow: '0 8px 30px 0 rgba(33, 150, 243, 0.15)',
            borderColor: 'rgba(33, 150, 243, 0.3)',
          },
        },
      },
    },
    MuiButton: {
      styleOverrides: {
        root: {
          borderRadius: 8,
          padding: '8px 16px',
        },
        containedPrimary: {
          background: 'linear-gradient(135deg, #2196f3 0%, #1565c0 100%)',
          boxShadow: '0 4px 14px 0 rgba(33, 150, 243, 0.3)',
          '&:hover': {
            background: 'linear-gradient(135deg, #1e88e5 0%, #0d47a1 100%)',
            boxShadow: '0 6px 20px 0 rgba(33, 150, 243, 0.4)',
          },
        },
        containedSecondary: {
          background: 'linear-gradient(135deg, #4caf50 0%, #2e7d32 100%)',
          boxShadow: '0 4px 14px 0 rgba(76, 175, 80, 0.3)',
          '&:hover': {
            background: 'linear-gradient(135deg, #43a047 0%, #1b5e20 100%)',
            boxShadow: '0 6px 20px 0 rgba(76, 175, 80, 0.4)',
          },
        },
      },
    },
    MuiDialog: {
      styleOverrides: {
        paper: {
          backgroundColor: '#112240',
          border: '1px solid rgba(255, 255, 255, 0.1)',
        },
      },
    },
    MuiTab: {
      styleOverrides: {
        root: {
          fontSize: '1rem',
          fontWeight: 600,
        },
      },
    },
  },
});

export default theme;
