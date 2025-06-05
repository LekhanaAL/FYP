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

class Prediction(Base):
    """Model for storing predictions"""
    __tablename__ = 'predictions'

    id = Column(Integer, primary_key=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)  # .tif, .jpg, etc.
    file_size = Column(Integer, nullable=False)  # in bytes
    upload_time = Column(DateTime, default=datetime.utcnow)
    prediction_path = Column(String(255), nullable=False)
    input_image_path = Column(String(255), nullable=False)
    
    # Prediction metrics
    prediction_min = Column(Float)
    prediction_max = Column(Float)
    prediction_mean = Column(Float)
    
    # Image dimensions
    input_height = Column(Integer)
    input_width = Column(Integer)
    input_channels = Column(Integer)
    
    # Processing time
    processing_time = Column(Float)  # in seconds

    def to_dict(self):
        """Convert model to dictionary"""
        return {
            'id': self.id,
            'filename': self.filename,
            'file_type': self.file_type,
            'file_size': self.file_size,
            'upload_time': self.upload_time.isoformat(),
            'prediction_path': self.prediction_path,
            'input_image_path': self.input_image_path,
            'prediction_min': self.prediction_min,
            'prediction_max': self.prediction_max,
            'prediction_mean': self.prediction_mean,
            'input_height': self.input_height,
            'input_width': self.input_width,
            'input_channels': self.input_channels,
            'processing_time': self.processing_time
        }

# Create database engine
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///deepwaternet.db')
engine = create_engine(DATABASE_URL)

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