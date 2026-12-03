Synthetic test fixture — NOT real parts. Used only by the unit tests so they do not
depend on the real catalog in config/catalog/ (which carries source links).

electronics.csv is the exception: a verbatim copy of config/catalog/electronics.csv (real part
numbers), kept here only so the M9 unit tests do not read config/.
