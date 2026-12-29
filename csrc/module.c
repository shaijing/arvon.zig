#include <Python.h>

extern PyObject *zigo_add(PyObject *, PyObject *);

static PyMethodDef methods[] = {
    {"add", zigo_add, METH_VARARGS, "Add two signed 64-bit integers."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "zigo._native",
    .m_size = 0,
    .m_methods = methods,
};

PyMODINIT_FUNC PyInit__native(void) {
    return PyModule_Create(&module);
}
