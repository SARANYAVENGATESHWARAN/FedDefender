"""
Database / Data Model (Section 16) implemented with SQLAlchemy ORM,
covering every entity listed in the documentation.
"""
from sqlalchemy import (
    Column, String, Integer, Float, DateTime, ForeignKey, JSON, Text
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class EnterpriseClient(Base):
    __tablename__ = "enterprise_client"
    client_id = Column(String, primary_key=True)
    status = Column(String, default="ACTIVE")
    last_seen = Column(DateTime, nullable=True)
    model_version = Column(Integer, default=0)


class FederatedRound(Base):
    __tablename__ = "federated_round"
    round_id = Column(Integer, primary_key=True)
    start_time = Column(DateTime)
    end_time = Column(DateTime, nullable=True)
    participants = Column(JSON, default=list)
    global_metric = Column(Float, nullable=True)


class ModelUpdateRecord(Base):
    __tablename__ = "model_update"
    id = Column(Integer, primary_key=True, autoincrement=True)
    round_id = Column(Integer, ForeignKey("federated_round.round_id"))
    client_id = Column(String, ForeignKey("enterprise_client.client_id"))
    sample_count = Column(Integer)
    validation_status = Column(String)


class SecurityEvent(Base):
    __tablename__ = "security_event"
    event_id = Column(String, primary_key=True)
    client_id = Column(String, ForeignKey("enterprise_client.client_id"))
    timestamp = Column(DateTime)
    features_ref = Column(String, nullable=True)
    prediction = Column(String)
    confidence = Column(Float)
    risk = Column(Float)


class HoneypotRecord(Base):
    __tablename__ = "honeypot"
    honeypot_id = Column(String, primary_key=True)
    client_id = Column(String, ForeignKey("enterprise_client.client_id"))
    profile = Column(String)
    state = Column(String)
    created_at = Column(DateTime)
    updated_at = Column(DateTime)


class HoneypotEvent(Base):
    __tablename__ = "honeypot_event"
    event_id = Column(String, primary_key=True)
    honeypot_id = Column(String, ForeignKey("honeypot.honeypot_id"))
    timestamp = Column(DateTime)
    source_indicator = Column(String)
    event_type = Column(String)
    severity = Column(String)


class Alert(Base):
    __tablename__ = "alert"
    alert_id = Column(String, primary_key=True)
    client_id = Column(String, ForeignKey("enterprise_client.client_id"))
    event_id = Column(String, ForeignKey("security_event.event_id"))
    level = Column(String)
    message = Column(Text)
    status = Column(String, default="OPEN")


class AuditLog(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True, autoincrement=True)
    actor = Column(String)
    action = Column(String)
    timestamp = Column(DateTime)
    log_metadata = Column(JSON, default=dict)
