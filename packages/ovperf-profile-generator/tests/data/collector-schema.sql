-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Minimal Nsight export tables with collector counters, for the package tests.
CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
        INSERT INTO StringIds VALUES (1,'GenericCounters'), (2,'FTrace'),
          (3,'cpu.process.utilization_ratio'), (4,'gpu.0.nvml_utilization_ratio'),
          (5,'gpu.1.utilization_ratio'), (6,'process.memory.rss_bytes'),
          (7,'cpu.system.utilization_ratio'), (8,'custom.temperature');
        CREATE TABLE GENERIC_EVENT_SOURCES(sourceId INTEGER PRIMARY KEY,nameId INTEGER);
        INSERT INTO GENERIC_EVENT_SOURCES VALUES (40,1),(41,1),(42,2);
        CREATE TABLE GENERIC_EVENT_TYPES(typeId INTEGER PRIMARY KEY,sourceId INTEGER,nameId INTEGER);
        INSERT INTO GENERIC_EVENT_TYPES VALUES
          (100,40,3),(101,41,3),(102,40,4),(103,40,5),(104,40,6),(105,40,7),
          (106,42,3),(107,40,8);
        CREATE TABLE ENUM_NSYS_GENERIC_EVENT_FIELD_TYPE(id INTEGER PRIMARY KEY,name TEXT);
        INSERT INTO ENUM_NSYS_GENERIC_EVENT_FIELD_TYPE VALUES (47,'Double'),(48,'Signed');
        CREATE TABLE GENERIC_EVENT_TYPE_FIELDS(typeId INTEGER,fieldIdx INTEGER,fieldNameId INTEGER,type INTEGER,size INTEGER,offset INTEGER);
        INSERT INTO GENERIC_EVENT_TYPE_FIELDS SELECT typeId,0,nameId,47,8,0 FROM GENERIC_EVENT_TYPES;
        CREATE TABLE GENERIC_EVENTS(genericEventId INTEGER PRIMARY KEY,timestamp INTEGER,rawTimestamp INTEGER,typeId INTEGER,globalTid INTEGER);
        CREATE TABLE GENERIC_EVENT_DATA(genericEventId INTEGER,fieldIdx INTEGER,doubleVal REAL);
