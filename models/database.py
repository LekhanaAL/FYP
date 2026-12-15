"""
Database models for DeepWaterNet
"""

from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, LargeBinary
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os

# Create base class for declarative models
Base = declarative_base()

# Schema changed (v2): the table is named predictions_v2 so an old deepwaternet.db
# with the previous columns doesn't break queries.

class Prediction(Base):
    """Model for storing predictions"""
    __tablename__ = 'predictions_v2'

    id = Column(Integer, primary_key=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)  # .tif, .jpg, etc.
    file_size = Column(Integer, nullable=False)  # in bytes
    upload_time = Column(DateTime, default=datetime.utcnow)
    prediction_path = Column(String(255), nullable=False)
    input_image_path = Column(String(255), nullable=False)
    
    overlay_path = Column(String(255))

    # Prediction metrics
    water_percentage = Column(Float)
    water_area_km2 = Column(Float)
    mean_confidence = Column(Float)
    water_iou = Column(Float)          # only when a ground-truth mask was uploaded

    # Image dimensions
    input_height = Column(Integer)
    input_width = Column(Integer)
    input_channels = Column(Integer)

    # Processing time
    processing_time = Column(Float)  # in seconds

    def to_dict(self):
        """Convert model to dictionary (paths returned as /static URLs)"""
        url = lambda p: '/' + p.replace(os.sep, '/') if p else None
        return {
            'id': self.id,
            'filename': self.filename,
            'file_type': self.file_type,
            'file_size': self.file_size,
            'upload_time': self.upload_time.isoformat() + 'Z',
            'rgb_url': url(self.input_image_path),
            'mask_url': url(self.prediction_path),
            'overlay_url': url(self.overlay_path),
            'water_percentage': self.water_percentage,
            'water_area_km2': self.water_area_km2,
            'mean_confidence': self.mean_confidence,
            'water_iou': self.water_iou,
            'input_height': self.input_height,
            'input_width': self.input_width,
            'input_channels': self.input_channels,
            'processing_time': self.processing_time,
        }


# Create database engine
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///deepwaternet.db')
engine = create_engine(DATABASE_URL, connect_args={'check_same_thread': False} if DATABASE_URL.startswith('sqlite') else {})

# Create all tables
Base.metadata.create_all(engine)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close() 