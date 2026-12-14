CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror
LDFLAGS ?= -ldl -lEGL -lGL -lGLX -lX11

all: atv2_oracle

atv2_oracle: atv2_oracle.cpp libretro_minimal.h
	$(CXX) $(CXXFLAGS) -o $@ atv2_oracle.cpp $(LDFLAGS)

clean:
	rm -f atv2_oracle

.PHONY: all clean
