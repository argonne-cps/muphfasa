# GNUmakefile for the cylinder-in-crossflow EB regression test (tests/regression/cylinder2d/).
# Needs embedded boundaries (USE_EB=TRUE); the local EBFunc.cpp shadows the
# default box in src/Geometry/EBFunc.cpp (VPATH, same mechanism as InitData.cpp).

TOP := ../../..

DIM ?= 2

USE_EB = TRUE

EBASE = test_cylinder2d

CEXE_sources += test_cylinder2d.cpp

include $(TOP)/Make.muphfasa
