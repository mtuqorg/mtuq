
#
# suppress warnings
#

# ObsPy returns numerous warnings of this type - FutureWarning: Passing 
# (type, 1) or '1type' as a synonym of type is deprecated; in a future version
# of numpy, it will be understood as (type, (1,)) / '(1,)type'.

import warnings
warnings.simplefilter(action='ignore',
    category=FutureWarning)


# Suppress Instaseis warning that gets raised unnecessarily during git+https
# installation

warnings.filterwarnings(action='ignore',
     message='.*'+'Use the proper pypi release or install from git.'+'.*')

                                                                             

#
# make key objects easily accessible
#

from mtuq.dataset import Dataset
from mtuq.greens_tensor.base import GreensTensor, GreensTensorList
from mtuq.event import Origin, Force, MomentTensor
from mtuq.station import Station
from mtuq.wavelet import Wavelet

from mtuq.grid import Grid, UnstructuredGrid
from mtuq.grid_search import MTUQDataArray, MTUQDataFrame, open_ds
from mtuq.misfit import PolarityMisfit, PolarityPampSPampRatioMisfit, WaveformMisfit
from mtuq.process_data import ProcessData


# commented out because of namespace conflict
#from mtuq.grid_search import grid_search


from importlib.metadata import entry_points
def _iter_group(group):
    # pkg_resources.iter_entry_points(group) replacement using importlib.metadata.
    try:
        return entry_points(group=group)
    # compatibility with older entry_points() behavior which returned a dict-like object keyed by group
    except TypeError:
        return entry_points().get(group, [])

from mtuq.io.clients.syngine import download_greens


# for backward compatibility
Misfit = WaveformMisfit
download_greens_functions = download_greens
download_greens_tensors = download_greens


#
# register I/O functions
#

def _load_entry_point(group, name):
    """ Loads only the named entry point, so that a client or reader whose
    dependencies are not installed does not prevent the others from being used
    """
    available = {ep.name: ep for ep in _iter_group(group)}
    if name not in available:
        raise ValueError("Unknown format: '%s'. Available formats: %s"
            % (name, ', '.join(sorted(available))))
    return available[name].load()


def open_db(path_or_url='', format='', **kwargs):
    """ Opens database containing Green's functions

    Returns a client that can then be used to generate ``GreensTensor`` 
    objects, as in the following example

    .. rubric:: Example

    .. code::

        db = open_db('axisem_database.nc', format='AxiSEM')
        greens = db.get_greens_tensors(stations, origin)

        
    """
    format = format.upper()
    client = _load_entry_point("greens_tensor_clients", format)
    return client(path_or_url=path_or_url, **kwargs)


def read(path='', format='', **kwargs):
    """ Reads waveform files from disk

    Reads files from specified path or url, parses waveform data based on the
    specified file format, and returns an ``mtuq.Dataset``, a container in
    which each element is an ObsPy stream corresponding to a single station
    """
    format = format.upper()
    reader = _load_entry_point("readers", format)
    return reader(path, **kwargs)


#
# ensures MPI will work, even if users create bound methods
#

import copyreg
import types

def _pickle_method(method):
    func_name = method.im_func.__name__
    obj = method.im_self
    cls = method.im_class
    return _unpickle_method, (func_name, obj, cls)


def _unpickle_method(func_name, obj, cls):
    for cls in cls.mro():
        try:
            func = cls.__dict__[func_name]
        except KeyError:
            pass
        else:
            break
    return func.__get__(obj, cls)

copyreg.pickle(types.MethodType, _pickle_method, _unpickle_method)



