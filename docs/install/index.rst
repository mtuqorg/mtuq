Installation
============

We recommend installing MTUQ under `Miniforge <https://conda-forge.org/download/>`_.


To install MTUQ, first download the source code:

.. code::

   git clone https://github.com/mtuqorg/mtuq.git
   cd mtuq


Create a conda virtual environment:

.. code::

   conda create --name=mtuq
   conda activate mtuq


Then install in editable mode:

.. code::

   conda env update --name=mtuq --file=env.yaml


Unpack seismic waveforms used by examples:

.. code::

    bash ./data/examples/unpack.bash
    bash ./data/tests/download.bash

Examples and tests find these data with ``mtuq.util.datapath``, which looks in the ``data`` directory of the MTUQ source tree.  To keep the data somewhere else, set the environment variable ``MTUQ_DATA_PATH`` to that location before running the two commands above; the commands then unpack and download to it, and the examples and tests read from it.  Green's functions downloaded from syngine are cached in ``greens_tensor/syngine/cache`` under the same location, if that directory exists, or otherwise in ``./syngine/cache``; to use another existing directory, pass it as ``cache_path`` to ``mtuq.download_greens``.


**Troubleshooting**

For troubleshooting common installation issues, please see `

- `general troubleshooting <https://mtuqorg.github.io/mtuq/install/issues.html>`_

- `graphics troubleshooting <https://mtuqorg.github.io/mtuq/install/graphics.html>`_



