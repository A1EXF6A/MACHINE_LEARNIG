import React, { useState, useEffect } from 'react';
import {
  Container,
  Typography,
  Grid,
  Card,
  CardContent,
  CardActions,
  Button,
  Box,
  AppBar,
  Toolbar,
  IconButton,
  Chip,
  Tabs,
  Tab,
  TextField,
  MenuItem,
  Select,
  InputLabel,
  FormControl,
  FormControlLabel,
  Switch,
  CircularProgress,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Alert,
  LinearProgress,
  Paper
} from '@mui/material';
import {
  ArrowBack as ArrowBackIcon,
  Psychology as PsychologyIcon,
  Timeline as TimelineIcon,
  BarChart as BarChartIcon,
  BubbleChart as BubbleChartIcon,
  Dashboard as DashboardIcon,
  ExpandMore as ExpandMoreIcon,
  LocalShipping as LocalShippingIcon,
  AltRoute as AltRouteIcon,
  PrecisionManufacturing as PrecisionManufacturingIcon,
  Inventory as InventoryIcon,
  MonetizationOn as MonetizationOnIcon,
  Layers as LayersIcon,
  ZoomIn as ZoomInIcon
} from '@mui/icons-material';

const BACKEND_URL = 'http://127.0.0.1:8000';

function App() {
  const [collections, setCollections] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  
  const [selectedCol, setSelectedCol] = useState(null);
  const [currentTab, setCurrentTab] = useState(0);
  const [activeModel, setActiveModel] = useState('rf');
  
  // Dynamic form state
  const [formInputs, setFormInputs] = useState({});
  const [predictionResult, setPredictionResult] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState(null);
  const [showResultDialog, setShowResultDialog] = useState(false);
  
  // Image viewer state
  const [zoomImage, setZoomImage] = useState(null);

  // Fetch collections from API
  useEffect(() => {
    fetch(`${BACKEND_URL}/api/collections`)
      .then((res) => {
        if (!res.ok) throw new Error('Error al conectar con la API de predicción');
        return res.json();
      })
      .then((data) => {
        setCollections(data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  // Set default inputs when selected collection changes
  useEffect(() => {
    if (selectedCol) {
      const defaults = {};
      Object.entries(selectedCol.featuresSchema).forEach(([key, schema]) => {
        defaults[key] = schema.default !== undefined ? schema.default : '';
      });
      setFormInputs(defaults);
      setPredictionResult(null);
      setPredictError(null);
    }
  }, [selectedCol]);

  const handleInputChange = (key, val) => {
    setFormInputs((prev) => ({ ...prev, [key]: val }));
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setPredicting(true);
    setPredictError(null);
    setPredictionResult(null);

    try {
      const res = await fetch(`${BACKEND_URL}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          collection: selectedCol.id,
          model: activeModel,
          features: formInputs,
        }),
      });

      if (!res.ok) {
        const errorData = await res.json();
        throw new Error(errorData.detail || 'Error en la predicción');
      }

      const result = await res.json();
      setPredictionResult(result);
      setShowResultDialog(true);
    } catch (err) {
      setPredictError(err.message);
    } finally {
      setPredicting(false);
    }
  };

  const getIcon = (iconName) => {
    switch (iconName) {
      case 'local_shipping': return <LocalShippingIcon sx={{ fontSize: 40 }} />;
      case 'alt_route': return <AltRouteIcon sx={{ fontSize: 40 }} />;
      case 'precision_manufacturing': return <PrecisionManufacturingIcon sx={{ fontSize: 40 }} />;
      case 'inventory': return <InventoryIcon sx={{ fontSize: 40 }} />;
      case 'monetization_on': return <MonetizationOnIcon sx={{ fontSize: 40 }} />;
      default: return <LayersIcon sx={{ fontSize: 40 }} />;
    }
  };

  // Group features by prefix (e.g. Producto.NombreProducto -> Producto)
  const getGroupedFeatures = () => {
    if (!selectedCol) return {};
    const groups = {};
    Object.entries(selectedCol.featuresSchema).forEach(([key, schema]) => {
      const parts = key.split('.');
      const groupName = parts.length > 1 ? parts[0] : 'General';
      if (!groups[groupName]) groups[groupName] = [];
      groups[groupName].push({ key, schema });
    });
    return groups;
  };

  if (loading) {
    return (
      <Box display="flex" flexDirection="column" justifyContent="center" alignItems="center" height="100vh" gap={2}>
        <CircularProgress size={60} color="primary" />
        <Typography variant="h6">Cargando modelos y configuraciones del sistema...</Typography>
      </Box>
    );
  }

  if (error) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" height="100vh">
        <Container maxWidth="sm">
          <Alert severity="error" variant="filled">
            <Typography variant="h6">Error de Conectividad</Typography>
            <Typography>{error}</Typography>
            <Button color="inherit" onClick={() => window.location.reload()} sx={{ mt: 2 }}>Reintentar</Button>
          </Alert>
        </Container>
      </Box>
    );
  }

  return (
    <Box sx={{ pb: 8 }}>
      {/* Premium Header AppBar */}
      <AppBar position="static" sx={{ background: '#112240', borderBottom: '1px solid rgba(255, 255, 255, 0.05)' }} elevation={0}>
        <Toolbar>
          <PsychologyIcon sx={{ mr: 2, color: '#2196f3', fontSize: 32 }} />
          <Typography variant="h5" component="div" sx={{ flexGrow: 1, fontFamily: 'Outfit', fontWeight: 800 }}>
            Bikes Predictive Studio
          </Typography>
          {selectedCol && (
            <Button
              startIcon={<DashboardIcon />}
              color="inherit"
              onClick={() => setSelectedCol(null)}
              sx={{ border: '1px solid rgba(255,255,255,0.2)' }}
            >
              Dashboard
            </Button>
          )}
        </Toolbar>
      </AppBar>

      {/* DASHBOARD PRINCIPAL */}
      {!selectedCol ? (
        <Container maxWidth="xl" sx={{ mt: 6 }}>
          <Box sx={{ mb: 6, textAlign: 'center' }}>
            <Typography variant="h3" component="h1" gutterBottom sx={{ fontWeight: 800, fontFamily: 'Outfit' }}>
              Modelos Predictivos Inteligentes
            </Typography>
            <Typography variant="h6" color="text.secondary" sx={{ maxWidth: '800px', mx: 'auto' }}>
              Plataforma empresarial de analítica predictiva. Selecciona cualquiera de las colecciones de negocio de Bikes para simular predicciones e inspeccionar análisis dimensionales.
            </Typography>
          </Box>

          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: { xs: '1fr', sm: '1fr 1fr' },
              gap: 4,
            }}
          >
            {collections.map((col) => (
              <Card key={col.id} sx={{ display: 'flex', flexDirection: 'column', position: 'relative' }}>
                {/* Decorative Colored Top Bar */}
                <Box sx={{ height: 6, width: '100%', bgcolor: col.color }} />
                <CardContent sx={{ flexGrow: 1, p: 4, display: 'flex', flexDirection: 'column' }}>
                  <Box display="flex" justifyContent="space-between" alignItems="center" sx={{ mb: 3 }}>
                    <Box sx={{ color: col.color, display: 'flex', alignItems: 'center', gap: 1.5 }}>
                      {getIcon(col.icon)}
                    </Box>
                    <Chip
                      label={col.taskType === 'classification' ? 'Clasificación' : 'Regresión'}
                      color={col.taskType === 'classification' ? 'warning' : 'primary'}
                      size="small"
                      sx={{ fontWeight: 'bold', px: 1 }}
                    />
                  </Box>
                  <Typography variant="h5" component="h2" gutterBottom sx={{ fontWeight: 800, fontFamily: 'Outfit', mb: 1.5 }}>
                    {col.displayName}
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 4, flexGrow: 1, lineHeight: 1.6 }}>
                    {col.description}
                  </Typography>

                  {/* Meta stats */}
                  <Box sx={{ mt: 'auto', p: 2.5, borderRadius: 2, bgcolor: 'rgba(255,255,255,0.02)', border: '1px solid rgba(255,255,255,0.05)' }}>
                    <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 2, mb: 2 }}>
                      <Box sx={{ borderRight: '1px solid rgba(255,255,255,0.05)', pr: 2 }}>
                        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5, fontWeight: 700, textTransform: 'uppercase', letterSpacing: 0.5 }}>
                          Variables
                        </Typography>
                        <Typography variant="h6" sx={{ fontWeight: 700 }}>
                          {col.numVariables}
                        </Typography>
                      </Box>
                      <Box>
                        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5, fontWeight: 700, textTransform: 'uppercase', letterSpacing: 0.5 }}>
                          {col.taskType === 'classification' ? 'F1 Score' : 'MAE'}
                        </Typography>
                        <Typography variant="h6" sx={{ fontWeight: 700 }}>
                          {col.f1Score}
                        </Typography>
                      </Box>
                    </Box>
                    <Box display="flex" justifyContent="space-between" alignItems="center" sx={{ pt: 2, borderTop: '1px solid rgba(255,255,255,0.05)' }}>
                      <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 700, textTransform: 'uppercase', letterSpacing: 0.5 }}>
                        {col.taskType === 'classification' ? 'Exactitud' : 'R² Rendimiento'}
                      </Typography>
                      <Typography variant="subtitle1" sx={{ fontWeight: 800, color: '#4caf50' }}>
                        {col.accuracy}
                      </Typography>
                    </Box>
                  </Box>
                </CardContent>
                <CardActions sx={{ p: 4, pt: 0 }}>
                  <Button
                    fullWidth
                    variant="contained"
                    onClick={() => {
                      setSelectedCol(col);
                      setCurrentTab(0);
                    }}
                    sx={{
                      py: 1.5,
                      fontWeight: 700,
                      fontSize: '0.95rem',
                      background: `linear-gradient(135deg, ${col.color} 0%, rgba(0,0,0,0.4) 100%)`,
                      '&:hover': {
                        background: `linear-gradient(135deg, ${col.color} 0%, rgba(0,0,0,0.6) 100%)`,
                        boxShadow: `0 6px 20px 0 ${col.color}44`
                      }
                    }}
                  >
                    Abrir Modelo
                  </Button>
                </CardActions>
              </Card>
            ))}
          </Box>
        </Container>
      ) : (
        /* VISTA DETALLE DE COLECCION */
        <Container maxWidth="xl" sx={{ mt: 4 }}>
          {/* Header & Back Button */}
          <Box display="flex" alignItems="center" gap={2} sx={{ mb: 3 }}>
            <IconButton onClick={() => setSelectedCol(null)} sx={{ border: '1px solid rgba(255,255,255,0.1)' }}>
              <ArrowBackIcon />
            </IconButton>
            <Box>
              <Typography variant="caption" color="text.secondary">COLECCIÓN DEL SISTEMA</Typography>
              <Typography variant="h4" sx={{ fontWeight: 800, fontFamily: 'Outfit' }}>{selectedCol.displayName}</Typography>
            </Box>
          </Box>

          {/* Metrics Overview Cards */}
          <Grid container spacing={2} sx={{ mb: 4 }}>
            {selectedCol.taskType === 'classification' ? (
              // Classification metrics
              <>
                <Grid item xs={12} sm={6} md={3}>
                  <Paper sx={{ p: 2, textAlign: 'center', bgcolor: '#112240' }}>
                    <Typography variant="caption" color="text.secondary">ACCURACY (RF)</Typography>
                    <Typography variant="h5" sx={{ fontWeight: 700, color: '#2196f3' }}>
                      {((selectedCol.metrics?.rf?.accuracy || 0) * 100).toFixed(1)}%
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={12} sm={6} md={3}>
                  <Paper sx={{ p: 2, textAlign: 'center', bgcolor: '#112240' }}>
                    <Typography variant="caption" color="text.secondary">PRECISION (RF)</Typography>
                    <Typography variant="h5" sx={{ fontWeight: 700, color: '#4caf50' }}>
                      {((selectedCol.metrics?.rf?.precision || 0) * 100).toFixed(1)}%
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={12} sm={6} md={3}>
                  <Paper sx={{ p: 2, textAlign: 'center', bgcolor: '#112240' }}>
                    <Typography variant="caption" color="text.secondary">RECALL (RF)</Typography>
                    <Typography variant="h5" sx={{ fontWeight: 700, color: '#ff9800' }}>
                      {((selectedCol.metrics?.rf?.recall || 0) * 100).toFixed(1)}%
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={12} sm={6} md={3}>
                  <Paper sx={{ p: 2, textAlign: 'center', bgcolor: '#112240' }}>
                    <Typography variant="caption" color="text.secondary">F1 SCORE (RF)</Typography>
                    <Typography variant="h5" sx={{ fontWeight: 700, color: '#e53935' }}>
                      {(selectedCol.metrics?.rf?.f1 || 0).toFixed(2)}
                    </Typography>
                  </Paper>
                </Grid>
              </>
            ) : (
              // Regression metrics
              <>
                <Grid item xs={12} sm={4}>
                  <Paper sx={{ p: 2, textAlign: 'center', bgcolor: '#112240' }}>
                    <Typography variant="caption" color="text.secondary">R² SCORE (Rendimiento)</Typography>
                    <Typography variant="h5" sx={{ fontWeight: 700, color: '#4caf50' }}>
                      {((selectedCol.metrics?.rf?.r2 || 0) * 100).toFixed(1)}%
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={12} sm={4}>
                  <Paper sx={{ p: 2, textAlign: 'center', bgcolor: '#112240' }}>
                    <Typography variant="caption" color="text.secondary">MAE (Error Absoluto Medio)</Typography>
                    <Typography variant="h5" sx={{ fontWeight: 700, color: '#2196f3' }}>
                      {(selectedCol.metrics?.rf?.mae || 0).toFixed(4)}
                    </Typography>
                  </Paper>
                </Grid>
                <Grid item xs={12} sm={4}>
                  <Paper sx={{ p: 2, textAlign: 'center', bgcolor: '#112240' }}>
                    <Typography variant="caption" color="text.secondary">MSE (Error Cuadrático Medio)</Typography>
                    <Typography variant="h5" sx={{ fontWeight: 700, color: '#ff9800' }}>
                      {(selectedCol.metrics?.rf?.mse || 0).toFixed(2)}
                    </Typography>
                  </Paper>
                </Grid>
              </>
            )}
          </Grid>

          {/* Navigation Tabs */}
          <Box sx={{ borderBottom: 1, borderColor: 'rgba(255,255,255,0.1)', mb: 4 }}>
            <Tabs value={currentTab} onChange={(e, val) => setCurrentTab(val)} textColor="primary" indicatorColor="primary">
              <Tab icon={<BarChartIcon />} iconPosition="start" label="Visualizaciones Estructuradas" />
              <Tab icon={<TimelineIcon />} iconPosition="start" label="Simulador de Predicción" />
            </Tabs>
          </Box>

          {/* TAB 0: VISUALIZACIONES */}
          {currentTab === 0 && (
            <Grid container spacing={4}>
              {[
                { title: 'Análisis PCA (2D)', desc: 'Mapa de reducción dimensional lineal que explica la variabilidad principal de las características.', file: 'pca.png', icon: <BubbleChartIcon /> },
                { title: 'Visualización t-SNE', desc: 'Agrupación no lineal de registros en dos dimensiones, ideal para encontrar patrones complejos.', file: 'tsne.png', icon: <PsychologyIcon /> },
                { title: 'Matriz de Correlación', desc: 'Asociación estadística entre variables numéricas para evaluar redundancia y fuerza relacional.', file: 'correlation_matrix.png', icon: <BarChartIcon /> }
              ].map((img, idx) => (
                <Grid item xs={12} md={4} key={idx}>
                  <Card sx={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
                    <CardContent sx={{ flexGrow: 1 }}>
                      <Box display="flex" alignItems="center" gap={1} sx={{ mb: 2, color: '#2196f3' }}>
                        {img.icon}
                        <Typography variant="h6" sx={{ fontWeight: 700 }}>{img.title}</Typography>
                      </Box>
                      <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
                        {img.desc}
                      </Typography>

                      <Box
                        component="div"
                        onClick={() => setZoomImage(`${BACKEND_URL}/api/images/${selectedCol.id}/${img.file}`)}
                        sx={{
                          width: '100%',
                          height: '240px',
                          borderRadius: 2,
                          overflow: 'hidden',
                          position: 'relative',
                          cursor: 'pointer',
                          backgroundColor: '#0a192f',
                          border: '1px solid rgba(255,255,255,0.05)',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          '&:hover .overlay': { opacity: 1 }
                        }}
                      >
                        <Box
                          component="img"
                          src={`${BACKEND_URL}/api/images/${selectedCol.id}/${img.file}`}
                          alt={img.title}
                          onError={(e) => {
                            e.target.src = 'https://placehold.co/600x400/112240/e6f1ff?text=Imagen+no+generada';
                          }}
                          sx={{ width: '100%', height: '100%', objectFit: 'contain' }}
                        />
                        {/* Hover Overlay */}
                        <Box
                          className="overlay"
                          sx={{
                            position: 'absolute',
                            top: 0,
                            left: 0,
                            right: 0,
                            bottom: 0,
                            bgcolor: 'rgba(10, 25, 47, 0.75)',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            opacity: 0,
                            transition: 'opacity 0.2s ease-in-out'
                          }}
                        >
                          <ZoomInIcon sx={{ fontSize: 40, color: '#2196f3' }} />
                        </Box>
                      </Box>
                    </CardContent>
                  </Card>
                </Grid>
              ))}
            </Grid>
          )}

          {/* TAB 1: FORMULARIO DINAMICO Y PREDICCION */}
          {currentTab === 1 && (
            <Grid container spacing={4}>
              {/* Left Side: Dynamic Form */}
              <Grid item xs={12} lg={8}>
                <Paper sx={{ p: 4, bgcolor: '#112240', border: '1px solid rgba(255,255,255,0.05)' }}>
                  <Box display="flex" justifyContent="space-between" alignItems="center" sx={{ mb: 4 }}>
                    <Typography variant="h5" sx={{ fontWeight: 700, fontFamily: 'Outfit' }}>
                      Valores de Entrada para el Formulario
                    </Typography>
                    {/* Model Selector Toggle */}
                    <Box display="flex" gap={1}>
                      <Button
                        variant={activeModel === 'rf' ? 'contained' : 'outlined'}
                        onClick={() => setActiveModel('rf')}
                        color="primary"
                        size="small"
                      >
                        Random Forest
                      </Button>
                      {selectedCol.metrics?.nn && (
                        <Button
                          variant={activeModel === 'nn' ? 'contained' : 'outlined'}
                          onClick={() => setActiveModel('nn')}
                          color="primary"
                          size="small"
                        >
                          Red Neuronal
                        </Button>
                      )}
                    </Box>
                  </Box>

                  <form onSubmit={handlePredict}>
                    {Object.entries(getGroupedFeatures()).map(([groupName, features]) => (
                      <Accordion key={groupName} defaultExpanded sx={{ mb: 2, bgcolor: '#1b2d4a', backgroundImage: 'none' }}>
                        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                          <Typography variant="subtitle1" sx={{ fontWeight: 700, textTransform: 'capitalize' }}>
                            Módulo: {groupName.replace('Tiempo', 'Temporal').replace('Producto', 'Producto / Artículo').replace('Proveedor', 'Proveedor de Envíos').replace('Ubicacion', 'Geografía')}
                          </Typography>
                        </AccordionSummary>
                        <AccordionDetails sx={{ p: 3 }}>
                          <Grid container spacing={3}>
                            {features.map(({ key, schema }) => (
                              <Grid item xs={12} sm={6} key={key}>
                                {schema.type === 'categorical' ? (
                                  <FormControl fullWidth size="small">
                                    <InputLabel id={`label-${key}`}>{key.split('.').pop()}</InputLabel>
                                    <Select
                                      labelId={`label-${key}`}
                                      value={formInputs[key] || ''}
                                      label={key.split('.').pop()}
                                      onChange={(e) => handleInputChange(key, e.target.value)}
                                    >
                                      {schema.categories.map((cat) => (
                                        <MenuItem key={cat} value={cat}>
                                          {cat}
                                        </MenuItem>
                                      ))}
                                    </Select>
                                  </FormControl>
                                ) : schema.type === 'boolean' ? (
                                  <FormControlLabel
                                    control={
                                      <Switch
                                        checked={!!formInputs[key]}
                                        onChange={(e) => handleInputChange(key, e.target.checked)}
                                        color="secondary"
                                      />
                                    }
                                    label={key.split('.').pop()}
                                  />
                                ) : (
                                  <TextField
                                    fullWidth
                                    size="small"
                                    type="number"
                                    label={key.split('.').pop()}
                                    value={formInputs[key] || ''}
                                    onChange={(e) => handleInputChange(key, e.target.value)}
                                    inputProps={{ step: 'any' }}
                                  />
                                )}
                              </Grid>
                            ))}
                          </Grid>
                        </AccordionDetails>
                      </Accordion>
                    ))}

                    {predictError && (
                      <Alert severity="error" sx={{ mt: 3 }}>{predictError}</Alert>
                    )}

                    <Box sx={{ mt: 4, display: 'flex', justifyContent: 'flex-end' }}>
                      <Button
                        type="submit"
                        variant="contained"
                        color="secondary"
                        size="large"
                        disabled={predicting}
                        startIcon={predicting ? <CircularProgress size={20} /> : <PsychologyIcon />}
                        sx={{ px: 6 }}
                      >
                        {predicting ? 'Procesando Predicción...' : 'Predecir'}
                      </Button>
                    </Box>
                  </form>
                </Paper>
              </Grid>

              {/* Right Side: Quick instructions */}
              <Grid item xs={12} lg={4}>
                <Paper sx={{ p: 4, bgcolor: '#112240', border: '1px solid rgba(255,255,255,0.05)', height: '100%' }}>
                  <Typography variant="h6" gutterBottom sx={{ fontWeight: 700 }}>
                    Guía de Simulación
                  </Typography>
                  <Typography variant="body2" color="text.secondary" paragraph>
                    Este simulador utiliza los artefactos serializados (`scaler.pkl`, `label_encoder.pkl`) y el modelo entrenado (`{activeModel === 'rf' ? 'rf_model' : 'nn_model'}.pkl`) para calcular una inferencia instantánea.
                  </Typography>
                  <Typography variant="body2" color="text.secondary" paragraph>
                    1. Rellena los datos en los módulos desplegables de la izquierda.
                  </Typography>
                  <Typography variant="body2" color="text.secondary" paragraph>
                    2. Activa o desactiva las banderas booleanas mediante los interruptores de Switch.
                  </Typography>
                  <Typography variant="body2" color="text.secondary" paragraph>
                    3. Presiona el botón de <strong>Predecir</strong> para enviar la información al pipeline del servidor.
                  </Typography>
                  <Box display="flex" justifyContent="center" sx={{ mt: 4, opacity: 0.2 }}>
                    <PsychologyIcon sx={{ fontSize: 120 }} />
                  </Box>
                </Paper>
              </Grid>
            </Grid>
          )}

          {/* RESULTS DIALOG */}
          <Dialog
            open={showResultDialog}
            onClose={() => setShowResultDialog(false)}
            maxWidth="sm"
            fullWidth
            PaperProps={{ sx: { borderRadius: 3 } }}
          >
            <DialogTitle sx={{ borderBottom: '1px solid rgba(255,255,255,0.1)', pb: 2, display: 'flex', alignItems: 'center', gap: 1.5 }}>
              <PsychologyIcon color="secondary" />
              <Typography variant="h6" component="span" sx={{ fontWeight: 800 }}>
                Resultado de Predicción Analítica
              </Typography>
            </DialogTitle>
            <DialogContent sx={{ mt: 2 }}>
              {predictionResult && (
                <Box>
                  {/* Predicted Value Card */}
                  <Paper
                    sx={{
                      p: 3,
                      mb: 3,
                      textAlign: 'center',
                      background: 'rgba(255,255,255,0.02)',
                      border: '1px dashed rgba(255,255,255,0.1)'
                    }}
                  >
                    <Typography variant="caption" color="text.secondary" display="block" sx={{ mb: 1, textTransform: 'uppercase' }}>
                      VALOR ESTIMADO POR EL MODELO
                    </Typography>
                    <Typography
                      variant="h3"
                      sx={{
                        fontWeight: 800,
                        color:
                          predictionResult.explanation.status === 'success'
                            ? '#4caf50'
                            : predictionResult.explanation.status === 'warning'
                            ? '#ff9800'
                            : '#2196f3'
                      }}
                    >
                      {predictionResult.task_type === 'classification'
                        ? predictionResult.prediction === 1
                          ? 'REPOSICIÓN REQUERIDA'
                          : 'INVENTARIO SUFICIENTE'
                        : selectedCol.id === 'FactAbastecimiento' || selectedCol.id === 'FactDistribucion'
                        ? `${predictionResult.prediction.toFixed(1)} días`
                        : `$${predictionResult.prediction.toLocaleString('es-ES', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`}
                    </Typography>
                  </Paper>

                  {/* Trust / Confidence Level */}
                  <Box sx={{ mb: 3 }}>
                    <Box display="flex" justifyContent="space-between" sx={{ mb: 1 }}>
                      <Typography variant="body2" color="text.secondary">Nivel de Confianza Estimado</Typography>
                      <Typography variant="body2" sx={{ fontWeight: 700 }} color={
                        predictionResult.explanation.confidence_label === 'Alta' ? '#4caf50' : '#ff9800'
                      }>
                        {predictionResult.explanation.confidence_value}% ({predictionResult.explanation.confidence_label})
                      </Typography>
                    </Box>
                    <LinearProgress
                      variant="determinate"
                      value={predictionResult.explanation.confidence_value}
                      color={
                        predictionResult.explanation.confidence_label === 'Alta' ? 'secondary' : 'warning'
                      }
                      sx={{ height: 10, borderRadius: 5 }}
                    />
                  </Box>

                  {/* Human Friendly Interpretation */}
                  <Alert
                    severity={predictionResult.explanation.status}
                    variant="outlined"
                    sx={{
                      bgcolor:
                        predictionResult.explanation.status === 'success'
                          ? 'rgba(76, 175, 80, 0.05)'
                          : predictionResult.explanation.status === 'warning'
                          ? 'rgba(255, 152, 0, 0.05)'
                          : 'rgba(33, 150, 243, 0.05)'
                    }}
                  >
                    <Typography variant="body1" sx={{ fontWeight: 500 }}>
                      {predictionResult.explanation.interpretation}
                    </Typography>
                  </Alert>
                </Box>
              )}
            </DialogContent>
            <DialogActions sx={{ p: 3, pt: 0 }}>
              <Button fullWidth onClick={() => setShowResultDialog(false)} variant="contained" color="primary">
                Aceptar
              </Button>
            </DialogActions>
          </Dialog>

          {/* FULLSCREEN IMAGE DIALOG */}
          <Dialog
            open={!!zoomImage}
            onClose={() => setZoomImage(null)}
            maxWidth="lg"
            fullWidth
            PaperProps={{ sx: { bgcolor: '#0a192f', backgroundImage: 'none' } }}
          >
            <DialogContent sx={{ p: 2, display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: '600px' }}>
              <Box
                component="img"
                src={zoomImage}
                alt="Visualización Zoom"
                sx={{ maxWidth: '100%', maxHeight: '80vh', objectFit: 'contain' }}
              />
            </DialogContent>
            <DialogActions>
              <Button onClick={() => setZoomImage(null)} color="primary" variant="contained">
                Cerrar
              </Button>
            </DialogActions>
          </Dialog>
        </Container>
      )}
    </Box>
  );
}

export default App;
