from mphdc import Runtime

if __name__ == '__main__':
    docs=['Annual percentage rate and loan interest','Capital gains tax on stock dividends','A dog chases a cat.']
    with Runtime() as model:
        codes=model.encode_retrieval(docs)
        index=model.build_index(codes)
        print('Model:',model.model_id)
        print('Packed bytes per document:',codes.packed.shape[1])
        for i in model.search('How are stock dividends taxed?',index,k=3):print(docs[i])
        full=model.encode(['I loved the film.','I hated the film.'])
        print('Affect similarity:',model.similarity(full,full, 'affect'))
